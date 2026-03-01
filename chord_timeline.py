import essentia.standard as es


def detect_chords(audio_path):
    """
    输入音频文件路径
    输出: [(time_in_seconds, chord_label), ...]
    """
    # 1. 加载音频 (自动转 mono, 44.1kHz)
    audio = es.MonoLoader(filename=audio_path)()

    # 2. 设置核心参数
    frame_size = 4096  # 每一帧的采样点数
    hop_size = 2048  # 每次滑动多少采样点
    sample_rate = 44100  # 音频采样率

    # 3. 初始化算法模块
    windowing = es.Windowing(type="hann")
    spectrum = es.Spectrum()
    spectral_peaks = es.SpectralPeaks(
        magnitudeThreshold=1e-05,  # 小于这个振幅的频率直接忽略
        maxPeaks=60,  # 最多保留多少个频率
    )
    hpcp = es.HPCP()

    # 4. 分帧
    frames = es.FrameGenerator(
        audio, frameSize=frame_size, hopSize=hop_size, startFromZero=True
    )
    # 保存
    hpcp_frames = []
    frame_times = []

    # 对每一帧做特征提取
    for i, frame in enumerate(frames):
        # 加窗
        windowed = windowing(frame)
        # FFT
        spec = spectrum(windowed)
        # 找主频
        freqs, mags = spectral_peaks(spec)
        # 转成 12 维音高向量
        hpcp_vector = hpcp(freqs, mags)
        # 保存
        hpcp_frames.append(hpcp_vector)
        # 计算时间戳
        time_sec = (i * hop_size) / sample_rate
        frame_times.append(time_sec)

    # 6. 和弦检测
    chords_detector = es.ChordsDetection()
    chords, strengths = chords_detector(hpcp_frames)

    # 7. 合并时间 + 和弦
    chord_timeline = list(zip(frame_times, chords))

    return chord_timeline


if __name__ == "__main__":
    audio_file = "test_audio/G.m4a"
    timeline = detect_chords(audio_file)
    beginning = 0.0
    end = 0.0
    current_chord = timeline[0][1]
    for time_sec, chord in timeline:
        if chord == current_chord:
            continue
        else:
            current_chord = chord
            end = time_sec
            print(f"{beginning:6.2f}s - {end:6.2f}s -> {chord}")
            beginning = time_sec
