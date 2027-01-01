#!/usr/bin/env python3
import asyncio
import base64
import gzip
import json
import os
import concurrent.futures
import random
import re
import shutil
import subprocess
import sys
import time

import requests

from telethon import TelegramClient, errors
from telethon.tl import types
from telethon.tl.functions.channels import GetParticipantRequest
from telethon.tl.functions.upload import SaveBigFilePartRequest
from telethon.tl.types import DocumentAttributeFilename, InputFileBig

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = json.load(open(os.path.join(HERE, 'index.json'), encoding='utf-8'))
CHANNEL = 'vomebook'
SESSION_ENV = os.environ.get('SESSION_ENV', 'TG_SESSION_1')
API_ID = int(os.environ.get('TG_API_ID', '4'))
API_HASH = os.environ.get('TG_API_HASH', '014b35b6184100b085b0d0572f9b5103')
PART_SIZE = 512 * 1024
UPLOAD_WORKERS = int(os.environ.get('UPLOAD_WORKERS', '8'))
HF_REPO = 'VoiceOfML/JiefangjunBao'
HF_WORKERS = int(os.environ.get('HF_WORKERS', '16'))
UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')
YEARS_RAW = (os.environ.get('YEARS') or 'all').strip()


def log(*a):
    print('[%s]' % time.strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def decode_session_to_file(env_name, path):
    raw = os.environ.get(env_name)
    if not raw:
        raise RuntimeError('missing secret ' + env_name)
    data = base64.b64decode(''.join(raw.split()))
    if data.startswith(b'\x1f\x8b'):
        data = gzip.decompress(data)
    if not data.startswith(b'SQLite format 3'):
        raise RuntimeError('bad session data for ' + env_name)
    with open(path, 'wb') as f:
        f.write(data)
    os.chmod(path, 0o600)


def get_filename(msg):
    d = getattr(msg, 'document', None)
    if not d:
        return None
    for a in getattr(d, 'attributes', []) or []:
        if isinstance(a, DocumentAttributeFilename):
            return a.file_name
    return None


def choose_workdir():
    candidates = []
    for base in ['/mnt/dfh_work', '/home/runner/work/_dfh_work', os.path.join(os.getcwd(), '_work')]:
        try:
            os.makedirs(base, exist_ok=True)
            st = os.statvfs(base)
            candidates.append((st.f_bavail * st.f_frsize, base))
        except Exception as e:
            log('workdir candidate failed', base, repr(e))
    if not candidates:
        raise RuntimeError('no workdir')
    candidates.sort(reverse=True)
    free, path = candidates[0]
    log('workdir', path, 'free %.2f GiB' % (free / 2**30))
    return path


async def download_one(client, msg, path, expected_size, file_name):
    if os.path.exists(path):
        if os.path.getsize(path) == expected_size:
            log('download skip existing', file_name)
            return
        os.remove(path)
    log('download start', file_name, expected_size)
    t0 = time.time()
    last = [time.time()]
    state = {'got': 0, 'last_bytes': 0, 'last_t': t0}

    def cb(received, total):
        now = time.time()
        state['got'] = received
        if now - last[0] >= 30 or (received and received >= expected_size):
            dt = now - max(t0, last[0])
            speed = (received - state['last_bytes']) / 2**20 / max(0.1, now - last[0])
            log('  dl %s %.2f/%.2f GiB %.1f MB/s' % (
                file_name, received / 2**30, expected_size / 2**30, speed))
            last[0] = now
            state['last_bytes'] = received

    await client.download_media(msg, file=path, progress_callback=cb)
    got = os.path.getsize(path)
    if got != expected_size:
        raise RuntimeError('download size mismatch %s: %d != %d' % (file_name, got, expected_size))
    log('download done', file_name, got, '%.1fs' % (time.time() - t0))


def hf_list_year(year):
    files = []
    url = ('https://huggingface.co/api/datasets/%s/tree/main/%s?recursive=true&limit=1000'
           % (HF_REPO, year))
    while url:
        for attempt in range(1, 9):
            try:
                s = requests.Session()
                s.trust_env = False
                r = s.get(url, timeout=60)
                if r.status_code == 429:
                    time.sleep(20)
                    continue
                r.raise_for_status()
                break
            except Exception as e:
                log('hf list retry', year, attempt, repr(e)[:160])
                time.sleep(min(30, 3 * attempt))
        else:
            raise RuntimeError('hf list failed for ' + year)
        for x in r.json():
            if x.get('type') == 'file':
                files.append((x['path'], int(x.get('size') or 0)))
        link = r.headers.get('link', '')
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    if not files:
        raise RuntimeError('no HF files for year ' + year)
    return files


def hf_download_file(path, expected_size, root):
    dest = os.path.join(root, path)
    if os.path.exists(dest) and os.path.getsize(dest) == expected_size:
        return expected_size
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = 'https://huggingface.co/datasets/%s/resolve/main/%s' % (
        HF_REPO, requests.utils.quote(path, safe='/'))
    tmp = dest + '.part'
    last = None
    for attempt in range(1, 9):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if have == expected_size:
            break
        if have > expected_size:
            os.remove(tmp)
            have = 0
        headers = {'User-Agent': UA}
        if have:
            headers['Range'] = 'bytes=%d-' % have
        try:
            s = requests.Session()
            s.trust_env = False
            with s.get(url, headers=headers, stream=True, timeout=(30, 120), allow_redirects=True) as r:
                if r.status_code == 429:
                    last = '429'
                    time.sleep(20)
                    continue
                if r.status_code not in (200, 206):
                    last = 'HTTP %d %s' % (r.status_code, r.text[:100])
                    time.sleep(min(20, 3 * attempt))
                    continue
                if have and r.status_code == 200:
                    have = 0
                mode = 'ab' if (have and r.status_code == 206) else 'wb'
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            got = os.path.getsize(tmp)
            if got == expected_size:
                os.replace(tmp, dest)
                return got
            last = 'size %d != %d' % (got, expected_size)
        except Exception as e:
            last = repr(e)
        time.sleep(min(20, 2 * attempt))
    raise RuntimeError('hf download failed %s: %s' % (path, last))


def hf_download_year(year, root):
    files = hf_list_year(year)
    total = sum(sz for _, sz in files)
    log('hf year', year, 'files', len(files), 'bytes', total,
        '%.2f GiB' % (total / 2**30), 'workers', HF_WORKERS)
    t0 = time.time()
    done = [0]
    done_files = [0]
    import threading
    lock = threading.Lock()
    last_log = [time.time()]
    last_bytes = [0]

    def one(path, size):
        got = hf_download_file(path, size, root)
        with lock:
            done[0] += got
            done_files[0] += 1
            now = time.time()
            if now - last_log[0] >= 30 or done_files[0] == len(files):
                speed = (done[0] - last_bytes[0]) / 2**20 / max(0.1, now - last_log[0])
                log('  hf %s %d/%d files %.2f/%.2f GiB %.1f MB/s' % (
                    year, done_files[0], len(files), done[0] / 2**30,
                    total / 2**30, speed))
                last_log[0] = now
                last_bytes[0] = done[0]
        return got

    with concurrent.futures.ThreadPoolExecutor(max_workers=HF_WORKERS) as ex:
        futs = [ex.submit(one, path, size) for path, size in files]
        while True:
            done_set, not_done = concurrent.futures.wait(futs, timeout=5)
            for f in done_set:
                f.result()
            if not not_done:
                break
    got_total = sum(os.path.getsize(os.path.join(root, p)) for p, _ in files)
    if got_total != total:
        raise RuntimeError('hf downloaded total mismatch %s: %d != %d' % (year, got_total, total))
    log('hf download done', year, '%.2f GiB' % (got_total / 2**30), '%.1fs' % (time.time() - t0))


def build_archive_from_hf(year, root, out_path):
    exe = shutil.which('7z') or shutil.which('7za')
    if not exe:
        raise RuntimeError('7z missing')
    if os.path.exists(out_path):
        os.remove(out_path)
    hf_download_year(year, root)
    year_dir = os.path.join(root, year)
    t0 = time.time()
    log('7z pack start', year, 'store (-mx=0)')
    subprocess.run([exe, 'a', '-t7z', '-mx=0', '-bd', out_path, year],
                   cwd=root, check=True, timeout=3600)
    log('7z pack done', year, os.path.getsize(out_path), '%.1fs' % (time.time() - t0))
    subprocess.run([exe, 'l', out_path], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                   check=True, timeout=600)
    log('7z list OK', year)
    shutil.rmtree(year_dir, ignore_errors=True)


async def upload_big_file(client, path, file_name):
    size = os.path.getsize(path)
    part_count = (size + PART_SIZE - 1) // PART_SIZE
    file_id = random.getrandbits(62) + 1
    log('upload start', file_name, 'size', size, 'parts', part_count, 'workers', UPLOAD_WORKERS)
    q = asyncio.Queue(maxsize=UPLOAD_WORKERS * 2)
    done = 0
    done_bytes = 0
    lock = asyncio.Lock()
    t0 = time.time()
    last_log = time.time()
    fatal = None

    async def producer():
        nonlocal fatal
        try:
            with open(path, 'rb') as f:
                for idx in range(part_count):
                    data = f.read(PART_SIZE)
                    if len(data) != PART_SIZE and idx < part_count - 1:
                        raise RuntimeError('short read at part %d' % idx)
                    await q.put((idx, data))
            for _ in range(UPLOAD_WORKERS):
                await q.put(None)
        except Exception as e:
            fatal = e
            log('upload producer error', repr(e))

    reconnect_lock = asyncio.Lock()
    last_err_log = [0.0]

    async def ensure_connected(reason):
        async with reconnect_lock:
            if client.is_connected():
                return True
            now = time.time()
            if now - last_err_log[0] >= 5:
                log('transport disconnected (%s), reconnecting' % reason)
                last_err_log[0] = now
            for attempt in range(1, 8):
                try:
                    await asyncio.wait_for(client.connect(), 60)
                    if client.is_connected():
                        log('reconnected')
                        return True
                except Exception as e:
                    now = time.time()
                    if now - last_err_log[0] >= 5:
                        log('reconnect error', type(e).__name__, repr(e)[:140])
                        last_err_log[0] = now
                    await asyncio.sleep(min(30, 3 * attempt))
            return False

    async def worker(wid):
        nonlocal done, done_bytes, fatal, last_log
        while True:
            item = await q.get()
            if item is None:
                return
            idx, data = item
            attempts = 0
            while True:
                if fatal is not None:
                    return
                attempts += 1
                if attempts > 80:
                    fatal = RuntimeError('upload part retries exhausted %d' % idx)
                    log('FATAL upload part retries exhausted', file_name, idx)
                    return
                try:
                    if not client.is_connected():
                        ok = await ensure_connected('before part')
                        if not ok:
                            raise ConnectionError('not connected')
                    ok = await client(SaveBigFilePartRequest(file_id, idx, part_count, data))
                    if not ok:
                        raise RuntimeError('SaveBigFilePart returned False')
                    async with lock:
                        done += 1
                        done_bytes += len(data)
                        now = time.time()
                        if now - last_log >= 30 or done == part_count:
                            log('  ul %s %d/%d parts %.2f/%.2f GiB %.1f MB/s' % (
                                file_name, done, part_count, done_bytes / 2**30, size / 2**30,
                                (done_bytes / 2**20) / max(0.1, now - t0)))
                            last_log = now
                    break
                except errors.FilePartsInvalidError as e:
                    fatal = e
                    log('FATAL FilePartsInvalidError', file_name, idx, repr(e))
                    return
                except errors.AuthKeyDuplicatedError as e:
                    fatal = e
                    log('FATAL AuthKeyDuplicatedError', file_name, idx, repr(e))
                    return
                except errors.FloodWaitError as e:
                    wait = min(300, int(getattr(e, 'seconds', 30)) + 2)
                    now = time.time()
                    if now - last_err_log[0] >= 5:
                        log('FloodWait upload', wait, 's')
                        last_err_log[0] = now
                    await asyncio.sleep(wait)
                    continue
                except (errors.InvalidBufferError, ConnectionError, OSError) as e:
                    wait = min(30, 4 + min(attempts, 5) * 3)
                    now = time.time()
                    if now - last_err_log[0] >= 5:
                        log('transport error', file_name, idx, type(e).__name__, repr(e)[:140],
                            'sleep', wait)
                        last_err_log[0] = now
                    await asyncio.sleep(wait)
                    await ensure_connected(type(e).__name__)
                    continue
                except Exception as e:
                    if attempts > 20:
                        fatal = e
                        log('FATAL upload part', file_name, idx, repr(e))
                        return
                    now = time.time()
                    if now - last_err_log[0] >= 5:
                        log('upload part retry', file_name, idx, attempts, repr(e)[:160])
                        last_err_log[0] = now
                    await asyncio.sleep(min(20, 2 * attempts))

    prod = asyncio.create_task(producer())
    workers = [asyncio.create_task(worker(i)) for i in range(UPLOAD_WORKERS)]
    await asyncio.gather(prod, *workers)
    if fatal is not None:
        raise fatal
    log('upload parts done', file_name, '%.1fs' % (time.time() - t0))
    return InputFileBig(file_id, part_count, file_name)


async def edit_media(client, entity, msg_id, inp, new_name, expected_size):
    for attempt in range(1, 9):
        try:
            log('edit media start msg', msg_id, new_name)
            msg = await client.edit_message(
                entity, msg_id, file=inp, force_document=True,
                attributes=[DocumentAttributeFilename(new_name)], link_preview=False)
            log('edit media returned', type(msg).__name__, getattr(msg, 'id', None))
            break
        except errors.FloodWaitError as e:
            wait = int(getattr(e, 'seconds', 30)) + 2
            log('FloodWait edit', wait, 's')
            await asyncio.sleep(wait)
        except Exception as e:
            log('edit media ERR', type(e).__name__, repr(e))
            raise
    msg = await client.get_messages(entity, ids=msg_id)
    fn = get_filename(msg)
    size = getattr(getattr(msg, 'document', None), 'size', None)
    log('verify edited msg', msg_id, fn, size)
    if fn != new_name or size != expected_size:
        raise RuntimeError('edited msg verify failed: fn=%r size=%r expected=%s/%d' % (
            fn, size, new_name, expected_size))
    return msg


async def delete_message(client, entity, msg_id):
    for attempt in range(1, 9):
        try:
            log('delete msg', msg_id)
            await client.delete_messages(entity, [msg_id])
            break
        except errors.FloodWaitError as e:
            wait = int(getattr(e, 'seconds', 30)) + 2
            log('FloodWait delete', wait, 's')
            await asyncio.sleep(wait)
        except Exception as e:
            log('delete ERR', type(e).__name__, repr(e))
            raise
    await asyncio.sleep(1)
    msg = await client.get_messages(entity, ids=msg_id)
    if msg is not None and getattr(msg, 'id', None) == msg_id:
        # MessageEmpty may come back as None or Message with empty service
        raise RuntimeError('message %s still exists after delete' % msg_id)
    log('delete verified', msg_id)


async def get_pair(client, entity, item):
    ids = [item['m1'], item['m2']]
    got = await client.get_messages(entity, ids=ids)
    if not isinstance(got, list):
        got = [got]
    return dict(zip(ids, got))


async def process_year(client, entity, item, workdir):
    year = item['year']
    m1, m2 = item['m1'], item['m2']
    final_name = year + '.7z'
    log('=== YEAR', year, 'msgs', m1, m2, 'total', item['total'], '===')

    pair = await get_pair(client, entity, item)
    msg1, msg2 = pair.get(m1), pair.get(m2)
    name1 = get_filename(msg1) if msg1 else None
    name2 = get_filename(msg2) if msg2 else None
    size1 = getattr(getattr(msg1, 'document', None), 'size', None)
    size2 = getattr(getattr(msg2, 'document', None), 'size', None)
    log('current state', 'm1=', (name1, size1), 'm2=', (name2, size2))

    if msg2 is None and name1 == final_name and size1:
        log('ALREADY_DONE', year)
        return 'already'
    if msg1 is None:
        raise RuntimeError('m1 missing for %s' % year)
    if name1 == final_name and size1 and msg2 is not None:
        log('already replaced m1; deleting extra m2', year, m2)
        await delete_message(client, entity, m2)
        return 'deleted_extra'
    if name1 != item['name1'] or size1 != item['size1']:
        raise RuntimeError('unexpected m1 state for %s: %r %r' % (year, name1, size1))
    if msg2 is None:
        raise RuntimeError('m2 missing before replacement for %s' % year)
    if name2 != item['name2'] or size2 != item['size2']:
        raise RuntimeError('unexpected m2 state for %s: %r %r' % (year, name2, size2))

    p1 = os.path.join(workdir, year + '.001.tmp')
    p2 = os.path.join(workdir, year + '.002.tmp')
    out = os.path.join(workdir, final_name)
    hf_root = os.path.join(workdir, 'hf')
    os.makedirs(hf_root, exist_ok=True)
    build_archive_from_hf(year, hf_root, out)
    got = os.path.getsize(out)
    with open(out, 'rb') as f:
        magic = f.read(32)
    if not magic.startswith(b"7z\xbc\xaf'\x1c"):
        raise RuntimeError('bad 7z header for %s: %r' % (year, magic[:16]))
    log('archive ready', out, got)

    try:
        inp = await upload_big_file(client, out, final_name)
        await edit_media(client, entity, m1, inp, final_name, got)
        log('REPLACE_OK', year, 'msg', m1, final_name, got)
        await delete_message(client, entity, m2)
        log('DELETE_OK', year, 'msg', m2)
    finally:
        try:
            os.remove(out)
        except FileNotFoundError:
            pass
        try:
            os.remove(p1)
        except FileNotFoundError:
            pass
        try:
            os.remove(p2)
        except FileNotFoundError:
            pass
    return 'replaced'


async def main():
    if YEARS_RAW.lower() == 'all':
        items = MANIFEST
    else:
        wanted = [x.strip() for x in YEARS_RAW.split(',') if x.strip()]
        byyear = {x['year']: x for x in MANIFEST}
        missing = [y for y in wanted if y not in byyear]
        if missing:
            raise RuntimeError('unknown years: %s' % missing)
        items = [byyear[y] for y in wanted]
    log('selected years', len(items), [x['year'] for x in items])
    workdir = choose_workdir()
    session_path = os.path.join(workdir, 'session.session')
    decode_session_to_file(SESSION_ENV, session_path)
    client = TelegramClient(
        session_path, API_ID, API_HASH,
        device_model='SamsungGalaxy A14 5G', system_version='SDK 33',
        app_version='13.4.6 (74219)', lang_code='en', system_lang_code='en-ca',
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
        log('CHANNEL', entity.id, getattr(entity, 'title', None), 'username', getattr(entity, 'username', None))
        part = await client(GetParticipantRequest(channel=entity, participant='me'))
        log('PARTICIPANT', type(part.participant).__name__)
        perms = await client.get_permissions(entity, 'me')
        log('PERMS is_admin=%s is_creator=%s edit_messages=%s delete_messages=%s post_messages=%s' % (
            perms.is_admin, perms.is_creator, perms.edit_messages, perms.delete_messages, perms.post_messages))
        try:
            log('ADMIN_RIGHTS', repr(getattr(part.participant, 'admin_rights', None)))
        except Exception as e:
            log('ADMIN_RIGHTS_ERR', repr(e))
        if os.environ.get('CHECK_ONLY') == '1':
            log('CHECK_ONLY_DONE')
            return
        if not perms.is_admin:
            raise RuntimeError('account is not admin')
        if not perms.edit_messages:
            raise RuntimeError('account lacks edit_messages admin right')
        if not perms.delete_messages:
            raise RuntimeError('account lacks delete_messages admin right')

        results = {}
        for item in items:
            results[item['year']] = await process_year(client, entity, item, workdir)
            log('PROGRESS', len(results), '/', len(items), item['year'], results[item['year']])
            await asyncio.sleep(1)
        log('ALL_DONE', json.dumps(results, ensure_ascii=False))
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
    try:
        asyncio.run(main())
    except Exception as e:
        log('FATAL', type(e).__name__, repr(e))
        raise
