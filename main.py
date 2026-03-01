from audio_preprocess import extract_clean_hpcp
from chord_detection import detect_chords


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

    beat_hpcp_np, beat_times, bpm = extract_clean_hpcp(audio_file)

    chords = detect_chords(beat_hpcp_np, beat_times)

    timeline = list(zip(beat_times, chords))
    chart = generate_chord_chart(timeline, bpm)
    print(chart)
