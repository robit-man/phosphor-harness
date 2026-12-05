import os
import termios
import unittest

from sophon_harness.terminal_input import hidden_password_prompt, spoken_password


class TerminalInputTests(unittest.TestCase):
    def test_only_the_current_hidden_prompt_accepts_secret_input(self):
        master, slave = os.openpty()
        try:
            receipt = {"text": "Fixture password: ", "session": {"tty": os.ttyname(slave)}}
            attributes = termios.tcgetattr(slave)
            attributes[3] |= termios.ECHO | termios.ICANON
            termios.tcsetattr(slave, termios.TCSANOW, attributes)
            self.assertFalse(hidden_password_prompt(receipt))
            attributes[3] &= ~termios.ECHO
            termios.tcsetattr(slave, termios.TCSANOW, attributes)
            self.assertTrue(hidden_password_prompt(receipt))
            receipt["text"] += "\nCompleted"
            self.assertFalse(hidden_password_prompt(receipt))
        finally:
            os.close(slave)
            os.close(master)

    def test_spell_and_cancel_are_explicit(self):
        self.assertEqual(spoken_password("Spell upper alpha bravo digit four dot."), "Ab4.")
        self.assertIsNone(spoken_password("Cancel password."))
        with self.assertRaises(ValueError):
            spoken_password("Unrecognized dictation")
