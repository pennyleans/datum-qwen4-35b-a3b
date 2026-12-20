import unittest
from followup import extend


class Tiny:
    def encode(self, question, add_special_tokens):
        self.ids = [200022] if question == 'control' else [38]
        return self

    def decode(self, sequence, skip_special_tokens):
        return '3'


class Branch(unittest.TestCase):
    def setUp(self):
        self.prefix = [1, 200022, 140680]
        self.reply = [328, 76976, 200023, 19, 200008]

    def test_skip_timing_tail(self):
        self.assertEqual(extend(self.prefix, self.reply + [1, 2], 'ask', Tiny()),
                         self.prefix + self.reply + [200022, 1556, 200023, 38, 200008, 200022, 140680])

    def test_invalid(self):
        for reply, text in [(self.reply[:-1], 'ask'), ([13, 200008], 'ask'),
                            (self.reply, '  '), (self.reply, 'control')]:
            with self.subTest(reply=reply, text=text), self.assertRaises(ValueError):
                extend(self.prefix, reply, text, Tiny())


if __name__ == '__main__':
    unittest.main()
