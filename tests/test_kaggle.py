from gammeldansk.compute.kaggle import MARK, PREFLIGHT


def test_preflight_code_compiles():
    compile(PREFLIGHT.format(mark=MARK, secret="S", repo="r"), "preflight", "exec")
