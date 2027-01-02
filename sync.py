#!/usr/bin/env python3
import asyncio
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid

import requests
from fuse import FUSE, Operations, FuseOSError

from transport import (
    log, decode_session_to_file, choose_workdir,
    upload_big_file, edit_media, delete_message, get_filename,
)

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = json.load(open(os.path.join(HERE, 'data.json'), encoding='utf-8'))
RESUME_PLANS_PATH = os.path.join(HERE, 'state.json')
RESUME_PLANS = json.load(open(RESUME_PLANS_PATH, encoding='utf-8')) if os.path.exists(RESUME_PLANS_PATH) else {}
REPO = 'VoiceOfML/SovMaterials'
CHANNEL = 'vomebook'
SESSION_ENV = os.environ.get('SESSION_ENV', 'TG_SESSION_1')
API_ID = int(os.environ.get('TG_API_ID', '4'))
API_HASH = os.environ.get('TG_API_HASH', '014b35b6184100b085b0d0572f9b5103')
HF_TOKEN = os.environ.get('HF_TOKEN', '')
UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')
VOLUME_MIB = int(os.environ.get('VOLUME_MIB', '4000'))
VOLUME_BYTES = VOLUME_MIB * 1024 * 1024
FOLDERS_RAW = (os.environ.get('FOLDERS') or 'all').strip()

def http_get_with_retries(url, headers, timeout=60, stream=False):
    last = None
    for attempt in range(1, 11):
        try:
            s = requests.Session()
            s.trust_env = False
            r = s.get(url, headers=headers, timeout=timeout, stream=stream, allow_redirects=True)
            if r.status_code == 200:
                return r
            if r.status_code == 429:
                last = '429'
                try:
                    r.close()
                except Exception:
                    pass
                time.sleep(30)
                continue
            last = 'HTTP %s %s' % (r.status_code, r.text[:150])
            try:
                r.close()
            except Exception:
                pass
        except Exception as e:
            last = repr(e)
        time.sleep(min(30, 2 * attempt))
    raise RuntimeError('GET failed %s: %s' % (url, last))


def fetch_tree(repo, folder):
    qfolder = urllib.parse.quote(folder, safe='')
    url = 'https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=true&limit=1000&expand=false' % (repo, qfolder)
    headers = {'Authorization': 'Bearer ' + HF_TOKEN} if HF_TOKEN else {}
    headers['User-Agent'] = UA
    items = []
    pages = 0
    while url:
        r = http_get_with_retries(url, headers, timeout=60)
        data = r.json()
        items.extend(data)
        pages += 1
        link = r.headers.get('link', '')
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
        if pages % 20 == 0:
            log('tree pages', pages, 'items', len(items))
    files = [x for x in items if x.get('type') == 'file']
    log('tree fetched', repo, folder, 'pages', pages, 'files', len(files),
        'bytes', sum(x.get('size') or 0 for x in files),
        'GiB %.2f' % (sum(x.get('size') or 0 for x in files) / 2**30))
    return items


def build_nodes(items, folder):
    nodes = {'/': {'type': 'dir', 'children': []}}
    child_sets = {'/': set()}

    def ensure_dir(path):
        parts = [p for p in path.strip('/').split('/') if p]
        cur = '/'
        for part in parts:
            nxt = ('/' + part) if cur == '/' else (cur + '/' + part)
            if nxt not in nodes:
                nodes[nxt] = {'type': 'dir'}
                child_sets[nxt] = set()
                child_sets[cur].add(part)
            cur = nxt
        return cur

    ensure_dir(folder)
    for x in items:
        p = x.get('path', '')
        if not p:
            continue
        if x.get('type') == 'directory':
            ensure_dir(p)
        elif x.get('type') == 'file':
            parent = p.rsplit('/', 1)[0] if '/' in p else ''
            if parent:
                ensure_dir(parent)
            vpath = '/' + p
            nodes[vpath] = {
                'type': 'file',
                'size': int(x.get('size') or 0),
                'hf_path': p,
            }
            parent_v = '/' + parent if parent else '/'
            child_sets.setdefault(parent_v, set()).add(p.rsplit('/', 1)[-1])
    for d, s in child_sets.items():
        nodes[d]['children'] = sorted(s)
    return nodes


class HFFuse(Operations):
    def __init__(self, nodes, repo, token, cache_dir):
        self.nodes = nodes
        self.repo = repo
        self.token = token
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.handles = {}
        self.next_fh = 1
        self._mu = threading.Lock()
        self._local = threading.local()
        self.stat_bytes = 0
        self.stat_files = 0
        self.last_log = time.time()
        self.cache = {}
        self.file_order = []
        def walk(path):
            n = self.nodes.get(path)
            if not n or n['type'] != 'dir':
                return
            for child in n.get('children') or []:
                cp = ('/' + child) if path == '/' else (path + '/' + child)
                if cp not in self.nodes:
                    continue
                if self.nodes[cp]['type'] == 'dir':
                    walk(cp)
                else:
                    self.file_order.append(cp)
        walk('/')
        self.order_index = {p: i for i, p in enumerate(self.file_order)}
        self.latest_idx = -1
        self.prefetch_ahead = int(os.environ.get('PREFETCH_AHEAD', '4'))
        self.prefetch_workers = int(os.environ.get('PREFETCH_WORKERS', '4'))
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=self.prefetch_workers)
        self.stop_evt = threading.Event()
        self.pf_thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self.pf_thread.start()
        log('FUSE files ordered', len(self.file_order), 'prefetch', self.prefetch_workers, self.prefetch_ahead)

    def _session(self):
        sess = getattr(self._local, 'sess', None)
        if sess is None:
            sess = requests.Session()
            sess.trust_env = False
            self._local.sess = sess
        return sess

    def _node(self, path):
        path = path or '/'
        if path != '/' and path.endswith('/'):
            path = path.rstrip('/')
        n = self.nodes.get(path)
        if not n:
            raise FuseOSError(2)
        return n

    def getattr(self, path, fh=None):
        n = self._node(path)
        now = 1700000000
        if n['type'] == 'dir':
            return {
                'st_mode': 0o40755,
                'st_nlink': 2,
                'st_size': 0,
                'st_uid': os.getuid(),
                'st_gid': os.getgid(),
                'st_atime': now,
                'st_mtime': now,
                'st_ctime': now,
            }
        sz = n['size']
        return {
            'st_mode': 0o100644,
            'st_nlink': 1,
            'st_size': sz,
            'st_blksize': 4096,
            'st_blocks': (sz + 511) // 512,
            'st_uid': os.getuid(),
            'st_gid': os.getgid(),
            'st_atime': now,
            'st_mtime': now,
            'st_ctime': now,
        }

    def readdir(self, path, fh):
        n = self._node(path)
        if n['type'] != 'dir':
            raise FuseOSError(20)
        return ['.', '..'] + list(n.get('children') or [])

    def access(self, path, mode):
        self._node(path)
        return 0

    def statfs(self, path):
        st = os.statvfs(self.cache_dir)
        return {
            'f_bsize': st.f_bsize,
            'f_frsize': st.f_frsize,
            'f_blocks': st.f_blocks,
            'f_bfree': st.f_bfree,
            'f_bavail': st.f_bavail,
            'f_files': st.f_files,
            'f_ffree': st.f_ffree,
            'f_namemax': 255,
        }

    def _download_raw(self, node):
        hf_path = node['hf_path']
        expected = int(node['size'])
        local = os.path.join(self.cache_dir, uuid.uuid4().hex)
        if expected == 0:
            open(local, 'wb').close()
            return local
        url = 'https://huggingface.co/datasets/%s/resolve/main/%s' % (
            self.repo, urllib.parse.quote(hf_path, safe='/'))
        headers = {'User-Agent': UA}
        if self.token:
            headers['Authorization'] = 'Bearer ' + self.token
        last = None
        sess = self._session()
        for attempt in range(1, 21):
            have = os.path.getsize(local) if os.path.exists(local) else 0
            if have == expected:
                break
            if have > expected:
                os.remove(local)
                have = 0
            h = dict(headers)
            if have:
                h['Range'] = 'bytes=%d-' % have
            try:
                with sess.get(url, headers=h, stream=True, timeout=(30, 180),
                              allow_redirects=True) as r:
                    if r.status_code == 429:
                        last = '429'
                        time.sleep(30)
                        continue
                    if r.status_code not in (200, 206):
                        last = 'HTTP %d %s' % (r.status_code, r.text[:120])
                        time.sleep(min(30, 3 * attempt))
                        continue
                    if have and r.status_code == 200:
                        have = 0
                    mode = 'ab' if (have and r.status_code == 206) else 'wb'
                    with open(local, mode) as f:
                        for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            with self._mu:
                                self.stat_bytes += len(chunk)
                                now = time.time()
                                if now - self.last_log >= 30:
                                    log('fuse download total %.2f GiB, %d files' % (
                                        self.stat_bytes / 2**30, self.stat_files))
                                    self.last_log = now
                got = os.path.getsize(local)
                if got == expected:
                    break
                last = 'size %d != %d' % (got, expected)
            except Exception as e:
                last = repr(e)
            time.sleep(min(30, 2 * attempt))
        if not os.path.exists(local) or os.path.getsize(local) != expected:
            try:
                os.remove(local)
            except Exception:
                pass
            raise RuntimeError('download failed %s: %s' % (hf_path, last))
        with self._mu:
            self.stat_files += 1
            if self.stat_files % 50 == 0:
                log('fuse downloaded files=%d bytes=%.2f GiB' % (
                    self.stat_files, self.stat_bytes / 2**30))
        return local

    def _download_task(self, path, node, st):
        try:
            local = self._download_raw(node)
            with self._mu:
                st['local'] = local
                st['state'] = 'ready'
        except Exception as e:
            with self._mu:
                st['err'] = e
                st['state'] = 'error'
            log('fuse download error', path, repr(e))
        finally:
            st['event'].set()

    def _ensure_prefetch(self, path):
        with self._mu:
            st = self.cache.get(path)
            if st is not None:
                return st
            node = self.nodes[path]
            st = {'state': 'downloading', 'local': None, 'err': None, 'event': threading.Event()}
            self.cache[path] = st
        self.pool.submit(self._download_task, path, node, st)
        return st

    def _prefetch_loop(self):
        while not self.stop_evt.is_set():
            tasks = []
            with self._mu:
                latest = self.latest_idx
                start = max(0, latest + 1)
                end = min(len(self.file_order), start + self.prefetch_ahead)
                to_start = []
                for p in self.file_order[start:end]:
                    if p not in self.cache:
                        node = self.nodes[p]
                        st = {'state': 'downloading', 'local': None, 'err': None, 'event': threading.Event()}
                        self.cache[p] = st
                        to_start.append((p, node, st))
                # clean up ready prefetched files far behind latest that were never opened
                for p, st in list(self.cache.items()):
                    idx = self.order_index.get(p, -1)
                    if idx >= 0 and idx < latest and st['state'] == 'ready':
                        loc = st.get('local')
                        if loc:
                            try:
                                os.remove(loc)
                            except Exception:
                                pass
                        self.cache.pop(p, None)
            for p, node, st in to_start:
                self.pool.submit(self._download_task, p, node, st)
            time.sleep(0.2)

    def open(self, path, flags):
        n = self._node(path)
        if n['type'] != 'file':
            raise FuseOSError(21)
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            raise FuseOSError(30)
        idx = self.order_index.get(path, -1)
        if idx > self.latest_idx:
            self.latest_idx = idx
        st = self._ensure_prefetch(path)
        st['event'].wait()
        if st.get('err') or not st.get('local'):
            raise FuseOSError(5)
        fp = open(st['local'], 'rb')
        with self._mu:
            fh = self.next_fh
            self.next_fh += 1
            self.handles[fh] = {'fp': fp, 'local': st['local'], 'path': path}
        return fh

    def read(self, path, size, offset, fh):
        h = self.handles.get(fh)
        if not h:
            raise FuseOSError(9)
        try:
            h['fp'].seek(offset)
            return h['fp'].read(size)
        except Exception as e:
            log('fuse read error', path, repr(e))
            raise FuseOSError(5)

    def release(self, path, fh):
        h = self.handles.pop(fh, None)
        if h:
            try:
                h['fp'].close()
            except Exception:
                pass
            try:
                os.remove(h['local'])
            except Exception:
                pass
        with self._mu:
            st = self.cache.get(path)
            if st and st.get('local') == (h or {}).get('local'):
                self.cache.pop(path, None)
        return 0


def fuse_serve(meta_path, mount_dir, cache_dir):
    nodes = json.load(open(meta_path))
    os.makedirs(mount_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    log('FUSE_SERVE_START', mount_dir, 'nodes', len(nodes))
    fs = HFFuse(nodes, os.environ['DATASET_REPO'], os.environ.get('HF_TOKEN', ''), cache_dir)
    FUSE(fs, mount_dir, foreground=True, nothreads=False, allow_other=False)




def candidate_volume_files(workdir, base_name):
    out = {}
    for name in os.listdir(workdir):
        if not name.startswith(base_name + '.'):
            continue
        suffix = name[len(base_name) + 1:]
        if re.fullmatch(r'\d{3}', suffix):
            out[int(suffix)] = name
    return out


async def process_folder(client, entity, item, workdir):
    folder = item['folder']
    old_ids = list(item['old_ids'])
    old_files = item['old_files']
    base_name = folder + '.7z'
    log('=== FOLDER', folder, 'old_msgs', len(old_ids), 'old_bytes', item['old_total'], '===')

    # Verify expected initial state before touching anything.
    plan = RESUME_PLANS.get(folder)
    msgs = await client.get_messages(entity, ids=old_ids)
    if not isinstance(msgs, list):
        msgs = [msgs]
    if len(msgs) != len(old_ids):
        raise RuntimeError('message count mismatch for %s' % folder)
    by_id = {}
    for mid, msg in zip(old_ids, msgs):
        if msg is None:
            raise RuntimeError('missing msg %s for %s' % (mid, folder))
        by_id[mid] = msg
    existing = {}
    missing_targets = {}
    expected_parts = None
    existing_sizes = {}
    if plan:
        existing = {int(k): int(v) for k, v in plan['existing'].items()}
        missing_targets = {int(k): int(v) for k, v in plan['missing_targets'].items()}
        expected_parts = int(plan['expected_parts'])
        plan_extra_ids = [int(x) for x in plan['extra_ids']]
        if sorted(list(existing) + list(missing_targets)) != list(range(1, expected_parts + 1)):
            raise RuntimeError('resume plan indices incomplete for %s' % folder)
        existing_ids = set(existing.values())
        if set(old_ids) != existing_ids | set(missing_targets.values()) | set(plan_extra_ids):
            raise RuntimeError('resume plan message ids mismatch for %s' % folder)
        for idx, mid in existing.items():
            msg = by_id[mid]
            fn = get_filename(msg)
            size = getattr(getattr(msg, 'document', None), 'size', None)
            exp_fn = '%s.%03d' % (base_name, idx)
            if fn != exp_fn or size != VOLUME_BYTES:
                raise RuntimeError('unexpected existing volume %s msg %s: got %r/%r expected %r/%r' % (
                    folder, mid, fn, size, exp_fn, VOLUME_BYTES))
            existing_sizes[idx] = size
        old_by_id = {exp['msg_id']: exp for exp in old_files}
        targets_by_msg = {mid: idx for idx, mid in missing_targets.items()}
        for mid in old_ids:
            if mid in existing_ids:
                continue
            exp = old_by_id[mid]
            msg = by_id[mid]
            fn = get_filename(msg)
            size = getattr(getattr(msg, 'document', None), 'size', None)
            ok_old = (fn == exp['file_name'] and size == exp['size'])
            ok_new = False
            if mid in targets_by_msg:
                idx = targets_by_msg[mid]
                exp_fn = '%s.%03d' % (base_name, idx)
                if idx < expected_parts:
                    ok_new = (fn == exp_fn and size == VOLUME_BYTES)
                else:
                    ok_new = (fn == exp_fn and size is not None)
            if not (ok_old or ok_new):
                raise RuntimeError('unexpected old state %s msg %s: got %r/%r expected %r/%r' % (
                    folder, mid, fn, size, exp['file_name'], exp['size']))
            if ok_new:
                log('OVERWRITE_PARTIAL_VOLUME', folder, idx, mid, fn, size)
        log('resume initial state verified existing=%d missing=%d extra=%d' % (
            len(existing), len(missing_targets), len(plan_extra_ids)))
    else:
        for exp, msg in zip(old_files, msgs):
            fn = get_filename(msg)
            size = getattr(getattr(msg, 'document', None), 'size', None)
            if fn != exp['file_name'] or size != exp['size']:
                raise RuntimeError('unexpected initial state %s msg %s: got %r/%r expected %r/%r' % (
                    folder, exp['msg_id'], fn, size, exp['file_name'], exp['size']))
        log('initial state verified')

    log('fetching HF tree', folder)
    items = fetch_tree(REPO, folder)
    file_items = [x for x in items if x.get('type') == 'file']
    if not file_items:
        raise RuntimeError('no files in HF folder ' + folder)
    total_size = sum(int(x.get('size') or 0) for x in file_items)
    split = total_size + 1024 * 1024 > VOLUME_BYTES
    est_parts = 1 if not split else ((total_size + 65536 + VOLUME_BYTES - 1) // VOLUME_BYTES)
    log('folder files=%d bytes=%d %.2f GiB split=%s est_parts=%d' % (
        len(file_items), total_size, total_size / 2**30, split, est_parts))
    if est_parts > len(old_ids):
        raise RuntimeError('estimated new parts %d > old messages %d for %s' % (
            est_parts, len(old_ids), folder))
    if plan:
        if not split or est_parts != expected_parts:
            raise RuntimeError('resume plan mismatch split=%s est_parts=%s expected=%s for %s' % (
                split, est_parts, expected_parts, folder))

    nodes = build_nodes(items, folder)
    meta_path = os.path.join(workdir, folder + '_nodes.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(nodes, f, ensure_ascii=False)
    mount_dir = os.path.join(workdir, 'mnt')
    cache_dir = os.path.join(workdir, 'cache')
    shutil.rmtree(mount_dir, ignore_errors=True)
    shutil.rmtree(cache_dir, ignore_errors=True)
    os.makedirs(mount_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    # remove stale outputs
    for name in os.listdir(workdir):
        if name.startswith(base_name):
            try:
                os.remove(os.path.join(workdir, name))
            except Exception:
                pass

    env = os.environ.copy()
    env['DATASET_REPO'] = REPO
    env['HF_TOKEN'] = HF_TOKEN
    fuse_proc = subprocess.Popen(
        [sys.executable, '-u', os.path.abspath(__file__), '--fuse-serve',
         meta_path, mount_dir, cache_dir], env=env)
    archive_proc = None
    try:
        t0 = time.time()
        while True:
            if fuse_proc.poll() is not None:
                raise RuntimeError('FUSE exited early rc=%s' % fuse_proc.returncode)
            if os.path.isdir(os.path.join(mount_dir, folder)):
                break
            if time.time() - t0 > 120:
                raise RuntimeError('FUSE mount timeout')
            await asyncio.sleep(0.5)
        log('FUSE mounted for', folder)

        exe = shutil.which('7z') or shutil.which('7za')
        if not exe:
            raise RuntimeError('7z missing')
        archive_base = os.path.join(workdir, base_name)
        cmd = [exe, 'a', '-t7z', '-mx=0', '-bd']
        if split:
            cmd.append('-v%dm' % VOLUME_MIB)
        cmd.extend([archive_base, folder])
        log('RUN7Z', 'cwd', mount_dir, 'cmd', cmd)
        archive_proc = await asyncio.create_subprocess_exec(*cmd, cwd=mount_dir)

        completed_idxs = set()
        paused = False

        def pause_7z():
            nonlocal paused
            if archive_proc and archive_proc.returncode is None and not paused:
                try:
                    archive_proc.send_signal(signal.SIGSTOP)
                    paused = True
                    log('7z paused')
                except Exception as e:
                    log('pause err', repr(e))

        def resume_7z():
            nonlocal paused
            if archive_proc and archive_proc.returncode is None and paused:
                try:
                    archive_proc.send_signal(signal.SIGCONT)
                    paused = False
                    log('7z resumed')
                except Exception as e:
                    log('resume err', repr(e))

        async def upload_to_target(idx, filename, target_id):
            p = os.path.join(workdir, filename)
            size = os.path.getsize(p)
            log('replace volume', filename, '-> msg', target_id, 'size', size)
            inp = await upload_big_file(client, p, filename)
            await edit_media(client, entity, target_id, inp, filename, size)
            completed_idxs.add(idx)
            log('REPLACE_VOLUME_OK', folder, filename, 'msg', target_id, 'size', size)
            try:
                os.remove(p)
            except Exception:
                pass

        async def handle_volume(idx, filename):
            p = os.path.join(workdir, filename)
            if plan:
                if idx in existing:
                    size = os.path.getsize(p)
                    if size != existing_sizes[idx]:
                        raise RuntimeError('rebuilt volume %d size %d != existing msg size %d' % (
                            idx, size, existing_sizes[idx]))
                    log('SKIP_EXISTING_VOLUME', folder, idx, filename, 'size', size)
                    completed_idxs.add(idx)
                    try:
                        os.remove(p)
                    except Exception:
                        pass
                elif idx in missing_targets:
                    await upload_to_target(idx, filename, missing_targets[idx])
                else:
                    raise RuntimeError('unexpected volume index %s for %s' % (idx, folder))
            else:
                if split:
                    if idx < 1 or idx > len(old_ids):
                        raise RuntimeError('volume index out of range %s for %s' % (idx, folder))
                    target_id = old_ids[idx - 1]
                else:
                    if idx != 0:
                        raise RuntimeError('unexpected single volume idx %s for %s' % (idx, folder))
                    target_id = old_ids[0]
                await upload_to_target(idx, filename, target_id)

        if split:
            while True:
                finals = candidate_volume_files(workdir, base_name)
                if finals:
                    max_idx = max(finals)
                    ready = [i for i in sorted(finals)
                             if i < max_idx and i not in completed_idxs]
                    if ready:
                        if archive_proc.returncode is None:
                            pause_7z()
                        try:
                            for idx in ready:
                                await handle_volume(idx, finals[idx])
                        finally:
                            resume_7z()
                if archive_proc.returncode is not None:
                    break
                await asyncio.sleep(1)
            rc = await archive_proc.wait()
            log('7z finished rc', rc)
            if rc != 0:
                raise RuntimeError('7z failed rc=%s for %s' % (rc, folder))
            finals = candidate_volume_files(workdir, base_name)
            for idx in sorted(finals):
                if idx not in completed_idxs:
                    await handle_volume(idx, finals[idx])
            all_idxs = sorted(completed_idxs)
            log('volumes final', all_idxs)
            if all_idxs != list(range(1, len(all_idxs) + 1)):
                raise RuntimeError('non-contiguous volumes %s' % all_idxs)
            actual_parts = len(all_idxs)
            if plan and actual_parts != expected_parts:
                raise RuntimeError('actual parts %d != expected %d for %s' % (
                    actual_parts, expected_parts, folder))
        else:
            rc = await archive_proc.wait()
            log('7z finished rc', rc)
            if rc != 0:
                raise RuntimeError('7z failed rc=%s for %s' % (rc, folder))
            if not os.path.exists(archive_base):
                raise RuntimeError('single archive missing for %s' % folder)
            await handle_volume(0, base_name)
            actual_parts = 1

        extra_ids = old_ids[actual_parts:]
        if plan:
            plan_extra_ids = sorted(int(x) for x in plan['extra_ids'])
            if sorted(extra_ids) != plan_extra_ids:
                raise RuntimeError('extra ids mismatch %s vs plan %s' % (extra_ids, plan_extra_ids))
        if extra_ids:
            log('deleting extra old messages', folder, extra_ids)
            for i in range(0, len(extra_ids), 20):
                chunk = extra_ids[i:i+20]
                for attempt in range(1, 9):
                    try:
                        await client.delete_messages(entity, chunk)
                        break
                    except Exception as e:
                        log('delete chunk retry', chunk, repr(e))
                        await asyncio.sleep(min(30, 3 * attempt))
                else:
                    raise RuntimeError('delete extra failed %s' % chunk)
                await asyncio.sleep(1)
            chk = await client.get_messages(entity, ids=extra_ids)
            if not isinstance(chk, list):
                chk = [chk]
            left = [mid for mid, m in zip(extra_ids, chk) if m is not None]
            if left:
                raise RuntimeError('extra messages still exist %s' % left)
            log('EXTRA_DELETED', folder, len(extra_ids))
        final_ids = old_ids[:actual_parts]
        fmsgs = await client.get_messages(entity, ids=final_ids)
        if not isinstance(fmsgs, list):
            fmsgs = [fmsgs]
        names = []
        for mid, m in zip(final_ids, fmsgs):
            if m is None:
                raise RuntimeError('final msg missing %s for %s' % (mid, folder))
            names.append(get_filename(m))
        if split:
            exp_names = sorted('%s.%03d' % (base_name, i) for i in range(1, actual_parts + 1))
        else:
            exp_names = [base_name]
        if sorted(names) != exp_names:
            raise RuntimeError('final names mismatch for %s: %r vs %r' % (folder, sorted(names), exp_names))
        log('FINAL_VERIFY', folder, 'parts', actual_parts, 'names_ok', True)
        log('FOLDER_DONE', folder, 'parts', actual_parts, 'deleted_extra', len(extra_ids))
    finally:
        try:
            if archive_proc and archive_proc.returncode is None:
                try:
                    archive_proc.send_signal(signal.SIGCONT)
                except Exception:
                    pass
                archive_proc.kill()
        except Exception:
            pass
        try:
            if fuse_proc.poll() is None:
                fuse_proc.terminate()
                try:
                    fuse_proc.wait(timeout=10)
                except Exception:
                    fuse_proc.kill()
        except Exception:
            pass
        try:
            subprocess.run(['fusermount3', '-u', mount_dir], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
        except Exception:
            pass
        try:
            subprocess.run(['fusermount', '-u', mount_dir], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
        except Exception:
            pass
        for name in os.listdir(workdir):
            if name.startswith(base_name):
                try:
                    os.remove(os.path.join(workdir, name))
                except Exception:
                    pass
        shutil.rmtree(cache_dir, ignore_errors=True)


async def main():
    if FOLDERS_RAW.lower() == 'all':
        items = MANIFEST
    else:
        wanted = [x.strip() for x in FOLDERS_RAW.split(',') if x.strip()]
        byf = {x['folder']: x for x in MANIFEST}
        missing = [f for f in wanted if f not in byf]
        if missing:
            raise RuntimeError('unknown folders %s' % missing)
        items = [byf[f] for f in wanted]
    log('selected folders', len(items), [x['folder'] for x in items])
    workdir = choose_workdir()
    session_path = os.path.join(workdir, 'sov_session.session')
    decode_session_to_file(SESSION_ENV, session_path)
    from telethon import TelegramClient
    from telethon.tl.functions.channels import GetParticipantRequest

    client = TelegramClient(
        session_path, API_ID, API_HASH,
        device_model='SamsungGalaxy S21', system_version='SDK 34',
        app_version='13.4.6 (74219)', lang_code='en', system_lang_code='en-US',
        connection_retries=10, request_retries=10, timeout=45, use_ipv6=False,
    )
    try:
        log('connecting')
        await asyncio.wait_for(client.connect(), 90)
        if not await client.is_user_authorized():
            raise RuntimeError('session not authorized')
        me = await client.get_me()
        log('ME id=%s username=%s premium=%s' % (me.id, getattr(me, 'username', None), getattr(me, 'premium', None)))
        entity = await client.get_entity(CHANNEL)
        log('CHANNEL', entity.id, getattr(entity, 'title', None))
        part = await client(GetParticipantRequest(channel=entity, participant='me'))
        log('PARTICIPANT', type(part.participant).__name__)
        try:
            log('ADMIN_RIGHTS', repr(getattr(part.participant, 'admin_rights', None)))
        except Exception:
            pass
        perms = await client.get_permissions(entity, 'me')
        log('PERMS is_admin=%s edit_messages=%s delete_messages=%s' % (
            perms.is_admin, perms.edit_messages, perms.delete_messages))
        if not perms.is_admin or not perms.edit_messages or not perms.delete_messages:
            raise RuntimeError('AC account lacks admin/edit/delete rights')
        if os.environ.get('CHECK_ONLY') == '1':
            log('CHECK_ONLY_DONE')
            return
        results = []
        for item in items:
            await process_folder(client, entity, item, workdir)
            results.append(item['folder'])
            log('PROGRESS', len(results), '/', len(items), item['folder'])
            await asyncio.sleep(1)
        log('ALL_SOV_DONE', json.dumps(results, ensure_ascii=False))
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass
        try:
            os.remove(session_path)
        except Exception:
            pass


if __name__ == '__main__':
    if len(sys.argv) >= 5 and sys.argv[1] == '--fuse-serve':
        fuse_serve(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        try:
            asyncio.run(main())
        except Exception as e:
            log('FATAL', type(e).__name__, repr(e))
            raise
