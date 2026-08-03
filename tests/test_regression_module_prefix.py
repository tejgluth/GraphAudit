from graphaudit.core import module_name


def test_strip_only_exact_src_package_prefix():
    assert module_name("src2/pkg.py") == "src2.pkg"
