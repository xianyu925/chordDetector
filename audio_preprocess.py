import numpy as np
import essentia
import essentia.standard as es


def extract_clean_hpcp(audio_path):

    # ===== 1. 加载音频 =====
    audio = es.MonoLoader(filename=audio_path)()
    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    # ===== 2. 参数 =====
    frame_size = 4096
    hop_size = 2048
    sample_rate = 44100

    windowing = es.Windowing(type="hann")
    spectrum = es.Spectrum()

    spectral_peaks = es.SpectralPeaks(
        magnitudeThreshold=1e-5,
        maxPeaks=80,
        orderBy="magnitude",
    )

    hpcp = es.HPCP(
        bandPreset=True,
        minFrequency=40,
        maxFrequency=5000,
    )

    # ===== 3. 帧级 HPCP =====
    frames = es.FrameGenerator(
        audio,
        frameSize=frame_size,
        hopSize=hop_size,
        startFromZero=True,
    )

    hpcp_frames = []
    frame_times = []

    frame_idx = 0

    for frame in frames:
        spec = spectrum(windowing(frame))
        freqs, mags = spectral_peaks(spec)

        mags = np.asarray(mags)
        mags[freqs < 200] *= 1.6

        if len(freqs) == 0:
            hpcp_vec = np.zeros(12)
        else:
            hpcp_vec = hpcp(freqs, mags)

        hpcp_frames.append(hpcp_vec)
        frame_times.append(frame_idx * hop_size / sample_rate)
        frame_idx += 1

    hpcp_np = np.array(hpcp_frames)
    frame_times_np = np.array(frame_times)

    # ===== 4. 节拍检测 =====
    rhythm_extractor = es.RhythmExtractor2013(method="multifeature")
    bpm, beats, _, _, _ = rhythm_extractor(audio)

    beats = np.array(beats)

    # ===== 5. 按拍聚合 =====
    beat_hpcp = []
    audio_duration = len(audio) / sample_rate
    beat_dur = 60.0 / bpm if bpm > 0 else hop_size / sample_rate

    for i, bt in enumerate(beats):

        start = bt
        end = beats[i + 1] if i + 1 < len(beats) else min(bt + beat_dur, audio_duration)

        idxs = np.where((frame_times_np >= start) & (frame_times_np < end))[0]

        if idxs.size == 0:
            nearest = np.argmin(np.abs(frame_times_np - start))
            vec = hpcp_np[nearest]
        else:
            vec = np.mean(hpcp_np[idxs], axis=0)

        beat_hpcp.append(vec)

    beat_hpcp_np = np.array(beat_hpcp)

    # ===== 6. 数据清洗 =====

    # 删除零向量
    energy = np.sum(beat_hpcp_np, axis=1)
    mask = energy > 1e-6

    beat_hpcp_np = beat_hpcp_np[mask]
    beats = beats[mask]

    # L2 归一化
    beat_hpcp_np = beat_hpcp_np / (
        np.linalg.norm(beat_hpcp_np, axis=1, keepdims=True) + 1e-8
    )

    # 小值抑制
    beat_hpcp_np[beat_hpcp_np < 0.1] = 0

    # ===== 7. 全局调性去偏 =====
    global_hpcp = np.mean(beat_hpcp_np, axis=0)

    # 防止除零
    global_hpcp = global_hpcp + 1e-6

    # 归一化
    global_hpcp = global_hpcp / np.linalg.norm(global_hpcp)

    # 用除法抑制主调
    beat_hpcp_np = beat_hpcp_np / global_hpcp

    return beat_hpcp_np.astype("float32"), beats, bpm
