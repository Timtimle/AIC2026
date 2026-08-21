from src.tasks.kis.routing import route_query


def test_ocr_count_color_and_spatial_routes() -> None:
    route = route_query('Two people stand beside a red sign that reads "STOP 24".')
    assert route.ocr
    assert route.count
    assert route.color
    assert route.spatial


def test_plain_visual_query_does_not_force_text_branches() -> None:
    route = route_query("A chef slices salmon on a cutting board.")
    assert not route.ocr
    assert not route.speech


def test_ocr_routes_generic_proper_name_without_name_specific_rule() -> None:
    route = route_query("Huỳnh Thanh Thảo sitting in a wheelchair during an interview")
    assert route.ocr is True


def test_ocr_routes_identifier_without_explicit_visible_text_words() -> None:
    route = route_query("A news clip from HTV9 about city traffic")
    assert route.ocr is True


def test_ordinary_sentence_does_not_activate_ocr_from_capitalized_first_word_only() -> None:
    route = route_query("A chef slices salmon and puts it into a pan")
    assert route.ocr is False
