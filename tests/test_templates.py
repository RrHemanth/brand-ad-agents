from brandads.templates import TEMPLATES


def test_templates_have_required_fields():
    required = {"id", "style", "background", "text_case", "text_size", "text_position",
                "transition", "transition_s", "motion"}
    assert all(required <= set(t) for t in TEMPLATES)
    assert len({t["id"] for t in TEMPLATES}) == len(TEMPLATES)