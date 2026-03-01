import essentia
import essentia.standard as es


def detect_chords(beat_hpcp_np, beat_times):

    beat_hpcp_list = [essentia.array(row.tolist()) for row in beat_hpcp_np]

    chords_detector = es.ChordsDetectionBeats()
    chords, _ = chords_detector(beat_hpcp_list, essentia.array(beat_times))

    return chords
