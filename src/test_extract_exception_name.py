import subprocess
import sys
import unittest

from step5_branch_flow import extract_exception_name

UNKNOWN = "未知异常（非零退出，stderr 中没有找到异常名）"


def real_stderr(code: str) -> str:
    """真实运行一段代码，拿到解释器打印的 traceback。"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    return result.stderr


class StopIterationTest(unittest.TestCase):
    def test_next_on_empty_generator(self):
        # 留出题 H-E6 的代码
        code = (
            'users = [{"name": "alice", "admin": False}, {"name": "bob", "admin": False}]\n'
            'first_admin = next(user for user in users if user["admin"])\n'
            'print(first_admin["name"])\n'
        )
        self.assertEqual(extract_exception_name(real_stderr(code)), "StopIteration")

    def test_stop_iteration_with_message(self):
        self.assertEqual(extract_exception_name(real_stderr('raise StopIteration("empty")')), "StopIteration")


class OtherNamesTest(unittest.TestCase):
    def test_builtin_error_still_works(self):
        self.assertEqual(extract_exception_name(real_stderr("[1, 2][5]")), "IndexError")

    def test_custom_exception_with_suffix_in_main(self):
        # __main__ 里定义的异常，traceback 不带模块前缀（打印为 "BadInputError: x"），靠后缀识别
        code = "class BadInputError(Exception):\n    pass\nraise BadInputError('x')\n"
        self.assertEqual(extract_exception_name(real_stderr(code)), "BadInputError")

    def test_custom_exception_without_suffix_in_main_is_unknown(self):
        # __main__ 里定义、名字也不带后缀：三类都不符合，按约定算未知
        code = "class Oops(Exception):\n    pass\nraise Oops('x')\n"
        self.assertEqual(extract_exception_name(real_stderr(code)), UNKNOWN)

    def test_module_prefix(self):
        stderr = "Traceback (most recent call last):\n  File \"x.py\", line 1\nmypkg.errors.BadThing: boom\n"
        self.assertEqual(extract_exception_name(stderr), "BadThing")

    def test_timeout_line_from_step3(self):
        self.assertEqual(extract_exception_name("TimeoutError: 运行超过 5 秒，已强制终止"), "TimeoutError")

    def test_empty_message_keeps_colon_space(self):
        self.assertEqual(extract_exception_name("Traceback (most recent call last):\nKeyError: "), "KeyError")

    def test_plain_stderr_text_is_not_exception(self):
        self.assertEqual(extract_exception_name("Done\nconfig.yaml\nTraceback (most recent call last):"), UNKNOWN)

    def test_warning_line_is_skipped_for_real_exception(self):
        stderr = "main.py:3: UserWarning: careful\n  warnings.warn('careful')\nTraceback (most recent call last):\nValueError: bad\n"
        self.assertEqual(extract_exception_name(stderr), "ValueError")

    def test_system_exit_and_keyboard_interrupt(self):
        self.assertEqual(extract_exception_name("SystemExit: 1"), "SystemExit")
        self.assertEqual(extract_exception_name("KeyboardInterrupt"), "KeyboardInterrupt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
