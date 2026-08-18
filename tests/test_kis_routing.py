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
