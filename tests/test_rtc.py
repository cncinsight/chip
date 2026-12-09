"""Real WebRTC loopback (aiortc both ends, localhost ICE): decoded pictures, not counters."""
import asyncio
import time
import numpy as np
import pytest
from conftest import make_engine
from chip_face.diagnostics import luma_stats, is_black

pytest.importorskip("aiortc")
from aiortc import RTCPeerConnection  # noqa: E402
from chip_face.rtc import FaceMediaSource, FaceVideoTrack, FaceAudioTrack, instrument_sender  # noqa: E402


async def connect_viewer(source, codec=None):
    """Returns (server_pc, viewer_pc, frame_queue, t_connected)."""
    server, viewer = RTCPeerConnection(), RTCPeerConnection()
    q: asyncio.Queue = asyncio.Queue()

    @viewer.on("track")
    def on_track(track):
        if track.kind != "video":
            return
        async def pump():
            while True:
                try:
                    f = await track.recv()
                except Exception:
                    return
                await q.put((time.perf_counter(), f.to_ndarray(format="rgb24")))
        asyncio.ensure_future(pump())

    vs = server.addTrack(FaceVideoTrack(source))
    server.addTrack(FaceAudioTrack(source))
    instrument_sender(vs, source.engine.diag)
    if codec:
        from aiortc.rtcrtpsender import RTCRtpSender
        caps = [c for c in RTCRtpSender.getCapabilities("video").codecs if c.mimeType.lower() == codec]
        for t in server.getTransceivers():
            if t.kind == "video":
                t.setCodecPreferences(caps)
    await server.setLocalDescription(await server.createOffer())
    await viewer.setRemoteDescription(server.localDescription)
    await viewer.setLocalDescription(await viewer.createAnswer())
    await server.setRemoteDescription(viewer.localDescription)
    return server, viewer, q, time.perf_counter()


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", ["video/vp8", "video/h264"])
async def test_first_picture_and_late_joiner(codec):
    from chip_face.render import ProceduralRenderer
    e = make_engine(renderer=ProceduralRenderer(1280, 720))
    e.set_state("Ready", t=0)
    src = FaceMediaSource(e)
    t_start = time.perf_counter()
    await src.start()
    s1, v1, q1, t1 = await connect_viewer(src, codec)
    t_first, img = await asyncio.wait_for(q1.get(), 10)
    m, nd = luma_stats(img)
    assert not is_black(m, nd), "first decoded frame must be a picture"
    first_frame_after_start = t_first - t_start
    # keep viewer 1 flowing, then join a second viewer mid-session
    await asyncio.sleep(1.5)
    s2, v2, q2, t2 = await connect_viewer(src, codec)
    t_late, img2 = await asyncio.wait_for(q2.get(), 10)
    m2, nd2 = luma_stats(img2)
    assert not is_black(m2, nd2), "late joiner's first decoded frame must be a picture"
    # PLI on the late viewer -> keyframe counted
    sender = [t for t in s2.getTransceivers() if t.kind == "video"][0].sender
    before = e.diag.keyframes_requested
    sender._send_keyframe()
    assert e.diag.keyframes_requested == before + 1
    # decoded frames sustained for viewer 1
    n0 = q1.qsize()
    await asyncio.sleep(2.0)
    rate = (q1.qsize() - n0) / 2.0
    snap = e.diag.snapshot()
    for pc in (s1, v1, s2, v2):
        await pc.close()
    await src.stop()
    print(f"\n[{codec}] first decoded frame {first_frame_after_start*1000:.0f} ms after source start "
          f"(signalling+ICE incl.), late joiner {1000*(t_late - t2):.0f} ms after connect, "
          f"viewer-1 decoded fps {rate:.1f}, diag {snap['frames_content_ok']}/{snap['frames_sampled']} content-ok")
    assert first_frame_after_start < 3.0
    assert rate > 15
    assert snap["black_while_live"] == 0
