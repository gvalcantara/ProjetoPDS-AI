"""Ensure each Hugging Face glob is passed as a separate include option."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
import sys
import unittest


class DownloadCommandTests(unittest.TestCase):
    def test_cli_patterns_are_repeated_options(self):
        for module, args, count in [
            ('download_soccertrack_mot', ['--dest', '/tmp/data', '--match', '117092'], 2),
            ('download_soccertrack_gsr', ['--dest', '/tmp/data', '--train', '117092', '--val', '117093', '--test', '128057'], 7),
        ]:
            with self.subTest(module=module):
                path = Path(__file__).resolve().parents[1] / 'tools' / f'{module}.py'
                spec = importlib.util.spec_from_file_location(module, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                with patch.object(sys, 'argv', [module, *args]), patch.object(mod.shutil, 'which', return_value='/usr/bin/hf'), patch.object(mod.subprocess, 'run') as run:
                    mod.main()
                cmd = run.call_args.args[0]
                self.assertEqual(cmd.count('--include'), count)
                for i, value in enumerate(cmd):
                    if value == '--include':
                        self.assertFalse(cmd[i + 1].startswith('--'))
                        self.assertTrue(i + 2 == len(cmd) or cmd[i + 2].startswith('--'))


if __name__ == '__main__':
    unittest.main()
