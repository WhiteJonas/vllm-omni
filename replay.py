import asyncio
import base64
import json
import sys
import urllib.parse
import wave
from pathlib import Path

import websockets

CHUNK = 6400  # 200 ms of PCM16 mono at 16 kHz
SILENCE = bytes(CHUNK)

def read_pcm(path):
    with wave.open(path, "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        pcm = wav.readframes(wav.getnframes())
    return pcm + bytes((-len(pcm)) % CHUNK)

async def replay(endpoint, model, mode, q1, q2):
    outdir = Path(sys.argv[7])
    outdir.mkdir(parents=True, exist_ok=True)
    outputs = []
    query = urllib.parse.urlencode({"duplex": "1", "autostart": "0", "model": model})
    async with websockets.connect(f"{endpoint}?{query}") as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {
            "modalities": ["audio", "text"], "voice": "default",
            "instructions": "Streaming Omni Conversation.",
            "extra_body": {"auto_response": True},
        }}))
        while True:
            event = json.loads(await asyncio.wait_for(ws.recv(), 15))
            if event["type"] == "error":
                raise RuntimeError(event)
            if event["type"] == "session.updated":
                break
        loop = asyncio.get_running_loop()
        start = loop.time()
        chunks = 0
        first_played = asyncio.Event()
        responses, ack_tasks = {}, []

        async def feed(pcm):
            nonlocal chunks
            for i in range(0, len(pcm), CHUNK):
                await asyncio.sleep(max(0, start + chunks * 0.2 - loop.time()))
                data = base64.b64encode(pcm[i:i + CHUNK]).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                    "audio": data, "format": "pcm16", "sample_rate_hz": 16000}))
                chunks += 1

        async def ack(rid, row):
            await asyncio.sleep(max(0, row["finish"] - loop.time()))
            await ws.send(json.dumps({"type": "playback.ack", "response_id": rid,
                "item_id": f"item_{rid}", "played_ms": row["ms"], "committed_ms": row["ms"]}))
            first_played.set()

        async def receive():
            async for raw in ws:
                e = json.loads(raw)
                kind = e["type"]
                if kind == "session.closed":
                    return
                if kind == "error":
                    raise RuntimeError(e)
                rid = e.get("response_id") or e.get("response", {}).get("id")
                if not rid:
                    continue
                row = responses.setdefault(rid, {"ms": 0, "finish": 0, "text": "", "pcm": bytearray(), "chunks": []})
                if kind == "response.output_audio.delta":
                    pcm = base64.b64decode(e["delta"], validate=True)
                    row["pcm"].extend(pcm)
                    row["chunks"].append(len(pcm))
                    ms = len(pcm) // 48
                    now = loop.time()
                    row["finish"] = max(now, row["finish"] or now + 0.4) + ms / 1000
                    row["ms"] += ms
                elif kind == "response.output_audio_transcript.delta":
                    row["text"] += e["delta"]
                elif kind == "response.done":
                    print(f"{loop.time()-start:.2f}s {e['response']['status']} {row['ms']} ms {row['text']}", flush=True)
                    if row["ms"]:
                        filename = f"reply-{len(outputs)+1}.wav"
                        with wave.open(str(outdir / filename), "wb") as audio:
                            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                            audio.writeframes(row["pcm"])
                        outputs.append(dict(file=filename, text=row["text"], status=e["response"]["status"],
                                            sample_rate=24000, chunk_bytes=row["chunks"]))
                        (outdir / "responses.json").write_text(json.dumps(outputs, indent=2, ensure_ascii=False)+"\n")
                        ack_tasks.append(asyncio.create_task(ack(rid, row)))

        reader = asyncio.create_task(receive())
        await feed(SILENCE * (int(sys.argv[6]) if mode == "delayed" else 5))
        if mode == "history":
            await feed(q1)
            while not first_played.is_set() and loop.time() - start < 25:
                await feed(SILENCE)
            if not first_played.is_set():
                raise RuntimeError("Q1 did not finish")
            if chunks > int(sys.argv[6]):
                raise RuntimeError(f"Playback ACK arrived too late for the captured timeline: {chunks}")
            await feed(SILENCE * (int(sys.argv[6]) - chunks))
        print(f"{loop.time()-start:.2f}s sending Q2", flush=True)
        await feed(q2)
        await feed(SILENCE * 70)
        await ws.send('{"type":"session.close"}')
        await asyncio.wait_for(reader, 5)
        for task in ack_tasks:
            task.cancel()

if __name__ == "__main__":
    endpoint, model, mode, q1_path, q2_path = sys.argv[1:6]
    asyncio.run(replay(endpoint, model, mode, read_pcm(q1_path), read_pcm(q2_path)))
