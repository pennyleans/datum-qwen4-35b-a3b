import io
from unittest import TestCase
from unittest.mock import patch
import ask


class Frontend(TestCase):
    def command(self, *args):
        with patch('sys.argv', ['ask.py','--model','target',*args]), \
             patch('sys.stdin', io.StringIO('')), patch('ask.subprocess.Popen') as launch:
            launch.return_value.__enter__.return_value.wait.return_value=0
            self.assertEqual(ask.main(),0)
            return launch.call_args.args[0]

    def test_ordinary(self):
        cmd=self.command()
        self.assertTrue(cmd[0].endswith('build/glimmer'))
        self.assertEqual(cmd[1],'--model')

    def test_assisted(self):
        cmd=self.command('--assistant','helper')
        self.assertTrue(cmd[0].endswith('build/draft'))
        self.assertTrue(cmd[1].endswith('/helper'))
        self.assertEqual(cmd[2],'--model')

    def test_explicit_launcher(self):
        cmd=self.command('--runtime','local-runner','--assistant','helper')
        self.assertTrue(cmd[0].endswith('/local-runner'))
        self.assertEqual(cmd[2],'--model')
