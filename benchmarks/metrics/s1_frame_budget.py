"""Score the two S1 allocation judgments against the delivered frame count."""

POINTS = {"full": 1.0, "partial": 0.5, "unmet": 0.0}


def score(rubric, judgments, actual_frames):
    expected_ids = [c["criterion_id"] for c in rubric["criteria"]]
    observed_ids = [j["criterion_id"] for j in judgments]
    if len(set(expected_ids)) != 2 or sorted(observed_ids) != sorted(expected_ids):
        raise ValueError("Expected exactly one judgment for each S1 criterion")
    content = 50 * sum(POINTS[j["rating"]] for j in judgments)
    correct_count = actual_frames == rubric["expected_frames"]
    return dict(expected_frames=rubric["expected_frames"], actual_frames=actual_frames,
                count_match=correct_count, content_score=content, s1=content if correct_count else 0.0)
