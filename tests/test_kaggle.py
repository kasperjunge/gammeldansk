from gammeldansk.compute.kaggle import kernel_code, preflight_code


def test_preflight_code_compiles():
    compile(preflight_code("S", "r"), "preflight", "exec")


def test_kernel_reads_token_from_dataset_then_secret():
    code = kernel_code("o/gd-run-x", 3600, 600, 60, "S")
    compile(code, "kernel", "exec")
    assert code.index("/kaggle/input/") < code.index("UserSecretsClient")
