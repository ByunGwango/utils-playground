import asyncio
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse

import requests
from telethon import TelegramClient
from transport import (
    log, decode_session_to_file, choose_workdir,
    upload_big_file, edit_media, get_filename,
)

API_ID = 4
API_HASH = '014b35b6184100b085b0d0572f9b5103'
CHANNEL = 'vomebook'
HF_TOKEN = os.environ.get('HF_TOKEN', '')
UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')
DOWNLOAD_WORKERS = int(os.environ.get('DOWNLOAD_WORKERS', '24'))

TASKS = [
    {
        'repo': 'VoiceOfML/Teachers',
        'hf_folder': 'A4 毛泽东主席/01-01 毛泽东全集',
        'root': '毛泽东全集',
        'archive': '毛泽东全集.7z',
        'msg_id': 796,
        'old_name': '毛泽东全集.7z.001',
        'old_size': 2097152000,
    },
    {
        'repo': 'VoiceOfML/MLMRL-Library',
        'hf_folder': '导师全集',
        'root': '毛泽东全集单篇',
        'archive': '毛泽东全集单篇.7z',
        'msg_id': 797,
        'old_name': '毛泽东全集.7z.002',
        'old_size': 1319177058,
    },
]

_tls = threading.local()
_rate_lock = threading.Lock()
_block_until = [0.0]
_cooldown = [10.0]
_last_429 = [0.0]

def wait_rate():
    while True:
        with _rate_lock:
            delay = _block_until[0] - time.time()
        if delay <= 0:
            return
        time.sleep(min(delay, 5.0))

def note_429():
    with _rate_lock:
        now = time.time()
        if now - _last_429[0] < 40:
            _cooldown[0] = min(300.0, _cooldown[0] * 2)
        else:
            _cooldown[0] = 10.0
        _last_429[0] = now
        _block_until[0] = max(_block_until[0], now + _cooldown[0])
        cd = _cooldown[0]
    log('hf 429 cooldown %.0fs' % cd)

def get_session():
    s = getattr(_tls, 's', None)
    if s is None:
        s = requests.Session()
        s.trust_env = False
        _tls.s = s
    return s


def http_get(url, headers=None, timeout=60, retries=10):
    last = None
    for attempt in range(1, retries + 1):
        try:
            s = get_session()
            r = s.get(url, headers=headers or {}, timeout=timeout, allow_redirects=True)
            if r.status_code == 200:
                return r
            if r.status_code == 429:
                last = '429'
                r.close()
                time.sleep(20)
                continue
            last = 'HTTP %s %s' % (r.status_code, r.text[:150])
            r.close()
        except Exception as e:
            last = repr(e)
        time.sleep(min(20, 2 * attempt))
    raise RuntimeError('GET failed %s: %s' % (url, last))


def list_tree(repo, folder):
    q = urllib.parse.quote(folder, safe='/')
    url = 'https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=true&limit=1000' % (repo, q)
    headers = {'Authorization': 'Bearer ' + HF_TOKEN} if HF_TOKEN else {}
    headers['User-Agent'] = UA
    out = []
    while url:
        r = http_get(url, headers=headers)
        out.extend(r.json())
        m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get('link', ''))
        url = m.group(1) if m else None
    files = [x for x in out if x.get('type') == 'file']
    return files


def download_file(repo, path, dest, expected_size):
    if os.path.exists(dest) and os.path.getsize(dest) == expected_size:
        return expected_size
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = 'https://huggingface.co/datasets/%s/resolve/main/%s' % (
        repo, urllib.parse.quote(path, safe='/'))
    headers = {'User-Agent': UA}
    if HF_TOKEN:
        headers['Authorization'] = 'Bearer ' + HF_TOKEN
    tmp = dest + '.part'
    last = None
    attempt = 0
    while attempt < 120:
        attempt += 1
        wait_rate()
        try:
            s = get_session()
            with s.get(url, headers=headers, stream=True, timeout=(30, 180), allow_redirects=True) as r:
                if r.status_code == 429:
                    last = '429'
                    r.close()
                    note_429()
                    attempt -= 1
                    continue
                if r.status_code != 200:
                    last = 'HTTP %s %s' % (r.status_code, r.text[:100])
                    r.close()
                    time.sleep(min(20, attempt * 2))
                    continue
                with open(tmp, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            got = os.path.getsize(tmp)
            if got == expected_size:
                os.replace(tmp, dest)
                return got
            last = 'size %d != %d' % (got, expected_size)
        except Exception as e:
            last = repr(e)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        time.sleep(min(20, attempt * 2))
    raise RuntimeError('download failed %s: %s' % (path, last))


def build_archive(task, workdir):
    repo = task['repo']
    hf_folder = task['hf_folder']
    root = task['root']
    work = os.path.join(workdir, 'build_' + task['archive'].replace('.7z', ''))
    stage = os.path.join(work, 'stage')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(stage, root), exist_ok=True)
    files = list_tree(repo, hf_folder)
    if not files:
        raise RuntimeError('no files for ' + hf_folder)
    total = sum(int(x.get('size') or 0) for x in files)
    log('TASK', task['archive'], 'files', len(files), 'bytes', total, '%.2f GiB' % (total / 2**30))
    jobs = []
    prefix = hf_folder.rstrip('/') + '/'
    for x in files:
        p = x['path']
        if not p.startswith(prefix):
            raise RuntimeError('unexpected path %s under %s' % (p, hf_folder))
        rel = p[len(prefix):]
        if not rel or rel.startswith('/') or '..' in rel.split('/'):
            raise RuntimeError('bad relative path %s' % p)
        dest = os.path.join(stage, root, *rel.split('/'))
        jobs.append((p, dest, int(x.get('size') or 0)))
    done = [0]
    done_bytes = [0]
    lock = threading.Lock()
    last_log = [time.time()]
    last_bytes = [0]

    def one(p, dest, sz):
        got = download_file(repo, p, dest, sz)
        with lock:
            done[0] += 1
            done_bytes[0] += got
            now = time.time()
            if now - last_log[0] >= 20 or done[0] == len(jobs):
                speed = (done_bytes[0] - last_bytes[0]) / 2**20 / max(0.1, now - last_log[0])
                log('  dl %s %d/%d %.2f/%.2f GiB %.1f MB/s' % (
                    task['archive'], done[0], len(jobs), done_bytes[0] / 2**30,
                    total / 2**30, speed))
                last_log[0] = now
                last_bytes[0] = done_bytes[0]
        return got

    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as ex:
        futs = [ex.submit(one, p, d, s) for p, d, s in jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    if done_bytes[0] != total:
        raise RuntimeError('downloaded bytes mismatch %d != %d' % (done_bytes[0], total))
    out_path = os.path.join(workdir, task['archive'])
    if os.path.exists(out_path):
        os.remove(out_path)
    exe = shutil.which('7z') or shutil.which('7za')
    if not exe:
        raise RuntimeError('7z missing')
    cmd = [exe, 'a', '-t7z', '-mx=0', '-bd', out_path, root]
    log('RUN7Z', cmd)
    rc = subprocess.run(cmd, cwd=stage).returncode
    if rc != 0:
        raise RuntimeError('7z failed rc=%s for %s' % (rc, task['archive']))
    size = os.path.getsize(out_path)
    log('ARCHIVE', task['archive'], 'size', size, '%.3f GiB' % (size / 2**30))
    if size > 2 * 1024 * 1024 * 1024:
        raise RuntimeError('archive %s exceeds 2GiB Telegram limit: %d' % (task['archive'], size))
    shutil.rmtree(stage, ignore_errors=True)
    return out_path, size


async def main():
    workdir = choose_workdir()
    built = []
    for t in TASKS:
        path, size = build_archive(t, workdir)
        built.append((t, path, size))
    session_path = os.path.join(workdir, 's2.session')
    decode_session_to_file('TG_SESSION_2', session_path)
    client = TelegramClient(
        session_path, API_ID, API_HASH,
        device_model='RealmeGT Neo 3T', system_version='SDK 31',
        app_version='13.5.0 (74949)', lang_code='en', system_lang_code='en-ca',
        connection_retries=10, request_retries=10, timeout=45, use_ipv6=False,
    )
    try:
        log('connecting')
        await asyncio.wait_for(client.connect(), 90)
        if not await client.is_user_authorized():
            raise RuntimeError('session not authorized')
        me = await client.get_me()
        log('ME id=%s first=%s last=%s premium=%s' % (
            me.id, getattr(me, 'first_name', None), getattr(me, 'last_name', None),
            getattr(me, 'premium', None)))
        entity = await client.get_entity(CHANNEL)
        log('CHANNEL', entity.id, getattr(entity, 'title', None))
        perms = await client.get_permissions(entity, 'me')
        log('PERMS is_admin=%s edit=%s delete=%s' % (
            perms.is_admin, perms.edit_messages, perms.delete_messages))
        if not perms.is_admin or not perms.edit_messages:
            raise RuntimeError('account lacks admin/edit permissions')
        ids = [t['msg_id'] for t in TASKS]
        msgs = await client.get_messages(entity, ids=ids)
        if not isinstance(msgs, list):
            msgs = [msgs]
        if any(m is None for m in msgs):
            raise RuntimeError('missing target messages %s' % ids)
        for t, m in zip(TASKS, msgs):
            fn = get_filename(m)
            sz = getattr(getattr(m, 'document', None), 'size', None)
            log('OLD', t['msg_id'], fn, sz, 'grouped', getattr(m, 'grouped_id', None))
            if fn != t['old_name'] or sz != t['old_size']:
                raise RuntimeError('unexpected state msg %s: got %r/%r expected %r/%r' % (
                    t['msg_id'], fn, sz, t['old_name'], t['old_size']))
        for t, path, size in built:
            log('upload start', t['archive'], size)
            inp = await upload_big_file(client, path, t['archive'])
            await edit_media(client, entity, t['msg_id'], inp, t['archive'], size)
            log('REPLACE_OK', t['msg_id'], t['archive'], size)
        fmsgs = await client.get_messages(entity, ids=ids)
        if not isinstance(fmsgs, list):
            fmsgs = [fmsgs]
        for t, m in zip(TASKS, fmsgs):
            fn = get_filename(m)
            sz = getattr(getattr(m, 'document', None), 'size', None)
            log('FINAL', t['msg_id'], fn, sz, 'grouped', getattr(m, 'grouped_id', None))
            if fn != t['archive']:
                raise RuntimeError('final filename mismatch msg %s: %r' % (t['msg_id'], fn))
        log('PACK_REPLACE_ALL_OK')
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass

asyncio.run(main())
