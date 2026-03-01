import numpy as np
import essentia
import essentia.standard as es


def detect_guitar_chords(audio_path):

    # ===== 1. 加载音频 =====
    audio = es.MonoLoader(filename=audio_path)()

    # Normalize（防止音量影响特征）
    audio = audio / np.max(np.abs(audio))

    # ===== 2. 参数设置 =====
    frame_size = 4096
    hop_size = 2048
    sample_rate = 44100

    windowing = es.Windowing(type="hann")
    spectrum = es.Spectrum()

    spectral_peaks = es.SpectralPeaks(
        magnitudeThreshold=1e-05,
        maxPeaks=80,
        orderBy="magnitude",
    )

    # HPCP 特征（核心）
    hpcp = es.HPCP(
        bandPreset=True,
        minFrequency=40,  # 吉他低音E≈82Hz
        maxFrequency=5000,
    )

    # ===== 3. HPCP提取 =====
    frames = es.FrameGenerator(
        audio,
        frameSize=frame_size,
        hopSize=hop_size,
        startFromZero=True,
    )

    hpcp_frames = []
    frame_times = []

    for frame in frames:

        spec = spectrum(windowing(frame))

        freqs, mags = spectral_peaks(spec)

        # 吉他低频强化
        mags = np.asarray(mags)
        mags[freqs < 200] *= 1.6

        if len(freqs) == 0:
            hpcp_frames.append(essentia.array(np.zeros(12, dtype="float32")))
        else:
            hpcp_vec = hpcp(freqs, mags)
            hpcp_frames.append(essentia.array(hpcp_vec))

        # 记录此帧的时间（秒）
        # 假设 FrameGenerator 从 0 开始，帧间隔 = hop_size / sample_rate
        if "frame_idx" not in locals():
            frame_idx = 0
        frame_times.append(frame_idx * (hop_size / sample_rate))
        frame_idx += 1

    # ===== 4. HPCP平滑（关键优化）=====
    smoothed = []
    window = 4

    for i in range(len(hpcp_frames)):
        start = max(0, i - window)
        avg = np.mean(hpcp_frames[start : i + 1], axis=0)
        smoothed.append(essentia.array(avg.astype("float32")))

    hpcp_frames = smoothed

    # ===== 5. 节拍检测 =====
    rhythm_extractor = es.RhythmExtractor2013(method="multifeature")

    bpm, beats, _, _, _ = rhythm_extractor(audio)
    beats = essentia.array(beats)

    # ===== 6. 按拍聚合 HPCP =====
    beat_times = beats
    frame_times_np = np.array(frame_times) if len(frame_times) > 0 else np.array([])

    hpcp_np = (
        np.array([np.array(v) for v in hpcp_frames])
        if len(hpcp_frames) > 0
        else np.zeros((0, 12))
    )

    beat_hpcp = []
    audio_duration = len(audio) / sample_rate
    # 每拍时长作为后备
    beat_dur = 60.0 / bpm if bpm and bpm > 0 else (hop_size / sample_rate)

    for i, bt in enumerate(beat_times):
        start = bt
        end = (
            beat_times[i + 1]
            if i + 1 < len(beat_times)
            else min(bt + beat_dur, audio_duration)
        )

        # 选取落在 [start, end) 的帧
        idxs = np.where((frame_times_np >= start) & (frame_times_np < end))[0]
        if idxs.size == 0:
            # 若区间内无帧，取最近一帧（以 start 为参照）
            nearest = np.argmin(np.abs(frame_times_np - start))
            vec = hpcp_np[nearest]
        else:
            vec = np.mean(hpcp_np[idxs], axis=0)

        beat_hpcp.append(essentia.array(vec.astype("float32")))

    # ===== 数据清洗 =====
    beat_hpcp_np = np.array(beat_hpcp)

    print("Before cleaning:", beat_hpcp_np.shape)

    # 删除零向量
    energy = np.sum(beat_hpcp_np, axis=1)
    mask = energy > 1e-6
    beat_hpcp_np = beat_hpcp_np[mask]
    beat_times = beat_times[mask]

    print("After zero removal:", beat_hpcp_np.shape)

    # L2 归一化
    beat_hpcp_np = beat_hpcp_np / (
        np.linalg.norm(beat_hpcp_np, axis=1, keepdims=True) + 1e-8
    )

    # 小值抑制
    beat_hpcp_np[beat_hpcp_np < 0.1] = 0

    # 转回 essentia 类型
    beat_hpcp = essentia.array(
        [essentia.array(v.astype("float32")) for v in beat_hpcp_np]
    )

    np.set_printoptions(threshold=np.inf, suppress=True, precision=2)
    print("  A    A#   B    C    C#   D    D#   E    F    F#   G    G#")
    print(beat_hpcp)
    print(beat_times)

    # ===== 7. 按拍检测和弦 =====
    chords_detector = es.ChordsDetectionBeats()
    chords, _ = chords_detector(beat_hpcp, beat_times)
    print(chords)

    # ===== 7. 输出时间轴 =====
    timeline = list(zip(beats, chords))
    print(bpm)
    return timeline, bpm


def generate_chord_chart(timeline, bpm, time_signature=4):
    beat_duration = 60 / bpm
    chart = []

    # 可用量化时值（拍数），以及对应后缀映射
    quant = [1.0, 0.5, 0.25, 0.125]
    suffix = {1.0: "", 0.5: "_", 0.25: "__", 0.125: "___"}

    def label_for_duration(chord_name, dur):
        # 选取最接近且不超过的量化时值
        for q in quant:
            if abs(dur - q) < 1e-6:
                return chord_name + suffix[q]
        # 若不是精确匹配，取最接近的量化（向下取）
        for q in quant:
            if dur >= q - 1e-8:
                return chord_name + suffix[q]
        return chord_name + suffix[quant[-1]]

    # 展开为 (label, beats) 列表
    entries = []
    for i in range(len(timeline) - 1):
        t1, chord = timeline[i]
        t2, _ = timeline[i + 1]
        duration = t2 - t1
        beats = duration / beat_duration

        # 将 beats 拆分为量化片段（贪心：优先使用最大量化）
        remaining = beats
        # 处理 >=1 的整数拍为多个 1.0
        if remaining >= 1.0:
            whole = int(round(remaining))
            for _ in range(whole):
                entries.append((chord, 1.0))
            remaining -= whole

        # 将剩余部分拆分为量化块
        while remaining > 1e-6:
            placed = False
            for q in quant:
                if q <= remaining + 1e-8:
                    entries.append((chord, q))
                    remaining -= q
                    placed = True
                    break
            if not placed:
                # 若剩余极小，使用最小量化补足并退出
                entries.append((chord, quant[-1]))
                break

    # 按小节拼装，确保每小节恰好为 time_signature（拍）
    measures = []
    cur = []
    cur_total = 0.0

    idx = 0
    while idx < len(entries):
        chord_name, dur = entries[idx]
        remaining_dur = dur

        while remaining_dur > 1e-8:
            space = time_signature - cur_total
            if remaining_dur <= space + 1e-8:
                # 放入当前小节
                cur.append((chord_name, remaining_dur))
                cur_total += remaining_dur
                remaining_dur = 0.0
                if abs(cur_total - time_signature) < 1e-8:
                    measures.append(cur)
                    cur = []
                    cur_total = 0.0
            else:
                # 需要拆分：把一部分填满当前小节
                cur.append((chord_name, space))
                measures.append(cur)
                cur = []
                remaining_dur -= space
                cur_total = 0.0

        idx += 1

    # 如果最后一个小节未满，用最后一个和弦填充（或用静音'N'）
    if cur_total > 1e-8 and cur_total < time_signature - 1e-8:
        fill_needed = time_signature - cur_total
        # 使用最后一个和弦名（若存在）或 'N' 填充
        filler_chord = cur[-1][0] if cur else (entries[-1][0] if entries else "N")
        remaining = fill_needed
        while remaining > 1e-8:
            for q in quant:
                if q <= remaining + 1e-8:
                    cur.append((filler_chord, q))
                    remaining -= q
                    break
            else:
                cur.append((filler_chord, quant[-1]))
                remaining -= quant[-1]
        measures.append(cur)

    # 格式化输出
    for m in measures:
        parts = [label_for_duration(name, dur) for name, dur in m]
        chart.append("| " + " ".join(parts) + " |")

    return " ".join(chart)


if __name__ == "__main__":
    audio_file = "test_audio/useless.mp3"

    timeline, bpm = detect_guitar_chords(audio_file)
    chart = generate_chord_chart(timeline, bpm)

    print(chart)
