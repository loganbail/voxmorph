import voxmorph


def test_version_is_a_string() -> None:
    assert isinstance(voxmorph.__version__, str)
    assert voxmorph.__version__.count(".") >= 2
