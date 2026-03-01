import essentia.standard as es
from collections import Counter
import numpy as np

AUDIO_PATH_LIST = [
    # "test_audio/#Fm.m4a",
    # "test_audio/#Gm.m4a",
    # "test_audio/A.m4a",
    # "test_audio/A7.m4a",
    # "test_audio/Am.m4a",
    # "test_audio/Bm.m4a",
    # "test_audio/C.m4a",
    # "test_audio/D.m4a",
    # "test_audio/Dm.m4a",
    # "test_audio/E.m4a",
    # "test_audio/Em.m4a",
    # "test_audio/F.m4a",
    # "test_audio/G.m4a",
    # "test_audio/G7.m4a",
    "test_audio/G_withBeat.m4a",
]

# 1. 读取音频（自动转 mono）
for AUDIO_PATH in AUDIO_PATH_LIST:
    audio = es.MonoLoader(filename=AUDIO_PATH)()

    # 2. 频谱 & HPCP
    windowing = es.Windowing(type="hann")
    spectrum = es.Spectrum()
    spectral_peaks = es.SpectralPeaks()
    hpcp = es.HPCP()

    frames = es.FrameGenerator(audio, frameSize=4096, hopSize=2048, startFromZero=True)

    hpcp_frames = []

    for frame in frames:
        spec = spectrum(windowing(frame))
        freqs, mags = spectral_peaks(spec)
        hpcp_frame = hpcp(freqs, mags)
        hpcp_frames.append(hpcp_frame)

    # 3. 和弦识别
    chord_detector = es.ChordsDetection()
    hpcp_frames_np = np.array(hpcp_frames)
    chords, strengths = chord_detector(hpcp_frames_np)
    np.set_printoptions(threshold=np.inf, suppress=True, precision=2)
    print("  A    A#   B    C    C#   D    D#   E    F    F#   G    G#")
    print(hpcp_frames_np)

    # 4. 统计最常出现的和弦
    chord_counter = Counter(chords)

    # 移除无效标签
    for invalid in ["N", ""]:
        chord_counter.pop(invalid, None)

    if chord_counter:
        best_chord = chord_counter.most_common(1)[0][0]
        print("Detected chord:", best_chord)
    else:
        print("No chord detected")
