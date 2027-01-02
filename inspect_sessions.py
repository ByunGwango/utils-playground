import asyncio, base64, gzip, os, sys, tempfile
from telethon import TelegramClient
from telethon.tl.functions.channels import GetParticipantRequest

API_ID = 4
API_HASH = '014b35b6184100b085b0d0572f9b5103'

def decode_session(env_name, path):
    raw = os.environ.get(env_name, '')
    if not raw:
        raise RuntimeError('missing ' + env_name)
    open(path, 'wb').write(gzip.decompress(base64.b64decode(raw)))

async def check_one(label, env_name):
    td = tempfile.mkdtemp(prefix='sess_')
    sp = os.path.join(td, 's.session')
    decode_session(env_name, sp)
    client = TelegramClient(sp, API_ID, API_HASH, connection_retries=5, request_retries=5, timeout=30, use_ipv6=False)
    try:
        await asyncio.wait_for(client.connect(), 60)
        auth = await client.is_user_authorized()
        print(f'=== {label} authorized={auth}', flush=True)
        if not auth:
            return
        me = await client.get_me()
        print(f'{label} ME id={me.id} first={me.first_name} last={me.last_name} username={me.username} premium={getattr(me,"premium",None)}', flush=True)
        try:
            ent = await client.get_entity('vomebook')
            print(f'{label} CHANNEL id={ent.id} title={getattr(ent,"title",None)} broadcast={getattr(ent,"broadcast",None)}', flush=True)
        except Exception as e:
            print(f'{label} CHANNEL_ERR {type(e).__name__} {e}', flush=True)
            return
        try:
            part = await client(GetParticipantRequest(channel=ent, participant='me'))
            print(f'{label} PART {type(part.participant).__name__}', flush=True)
        except Exception as e:
            print(f'{label} PART_ERR {type(e).__name__} {e}', flush=True)
        try:
            perms = await client.get_permissions(ent, 'me')
            print(f'{label} PERMS is_admin={getattr(perms,"is_admin",None)} edit={getattr(perms,"edit_messages",None)} delete={getattr(perms,"delete_messages",None)}', flush=True)
        except Exception as e:
            print(f'{label} PERMS_ERR {type(e).__name__} {e}', flush=True)
        try:
            ids = list(range(790, 806))
            msgs = await client.get_messages(ent, ids=ids)
            if not isinstance(msgs, list): msgs = [msgs]
            for mid, msg in zip(ids, msgs):
                if msg is None:
                    print(f'{label} MSG {mid} None', flush=True); continue
                doc = getattr(msg, 'document', None)
                fn = None
                if doc:
                    for a in getattr(doc, 'attributes', []) or []:
                        if type(a).__name__ == 'DocumentAttributeFilename':
                            fn = a.file_name
                txt = (getattr(msg, 'message', None) or '').replace('\n', ' ')[:300]
                print(f'{label} MSG {mid} grouped={getattr(msg,"grouped_id",None)} fn={fn!r} size={getattr(doc,"size",None)} text={txt!r}', flush=True)
        except Exception as e:
            print(f'{label} MSGS_ERR {type(e).__name__} {e}', flush=True)
    except Exception as e:
        print(f'{label} CONN_ERR {type(e).__name__} {e}', flush=True)
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass
        for n in os.listdir(td):
            try: os.remove(os.path.join(td, n))
            except Exception: pass
        try: os.rmdir(td)
        except Exception: pass

async def main():
    await check_one('S1', 'K1')
    await check_one('S2', 'K2')

asyncio.run(main())
