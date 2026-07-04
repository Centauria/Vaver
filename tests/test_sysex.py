import unittest
from unittest.mock import MagicMock, patch

from mido import Message

from vaver.midi.port import MidiPort


class TestSendSysEx(unittest.TestCase):
    """Tests for SysEx message sending."""

    def _create_port(self):
        port = MidiPort(channel=1)
        port._output = MagicMock()
        return port

    def test_send_sysex_strips_f0_f7(self):
        port = self._create_port()
        data = [0xF0, 0x43, 0x10, 0x00, 0x01, 0x0A, 0xF7]
        port.send_sysex(data)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        # F0/F7 should be stripped
        self.assertEqual(sent_msg.data, (0x43, 0x10, 0x00, 0x01, 0x0A))

    def test_send_sysex_without_f0_f7(self):
        port = self._create_port()
        data = [0x43, 0x10, 0x00, 0x01, 0x0A]
        port.send_sysex(data)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        self.assertEqual(sent_msg.data, (0x43, 0x10, 0x00, 0x01, 0x0A))

    def test_send_sysex_raises_without_output(self):
        port = MidiPort(channel=1)
        with self.assertRaises(RuntimeError):
            port.send_sysex([0x43, 0x10])


class TestSendDx7Param(unittest.TestCase):
    """Tests for DX7 SysEx parameter change messages."""

    def _create_port(self, channel=1):
        port = MidiPort(channel=channel)
        port._output = MagicMock()
        return port

    def test_send_dx7_param_low_group(self):
        port = self._create_port(channel=1)
        port.send_dx7_param(10, 64)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        # param 10 <= 127 -> group 0x00, pp = 10
        # channel 0 (ch=1 -> 0), sub_status 0x10
        expected = (0x43, 0x10, 0x00, 0x0A, 0x40)
        self.assertEqual(sent_msg.data, expected)

    def test_send_dx7_param_high_group(self):
        port = self._create_port(channel=1)
        port.send_dx7_param(140, 100)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        # param 140 > 127 -> group 0x01, pp = 140 - 128 = 12
        expected = (0x43, 0x10, 0x01, 0x0C, 0x64)
        self.assertEqual(sent_msg.data, expected)

    def test_send_dx7_param_channel_mask(self):
        port = self._create_port(channel=16)
        port.send_dx7_param(50, 80)
        sent_msg = port._output.send.call_args[0][0]
        # channel 16 -> 15 -> 0x0F
        expected = (0x43, 0x1F, 0x00, 0x32, 0x50)
        self.assertEqual(sent_msg.data, expected)

    def test_send_dx7_param_invalid_param_raises(self):
        port = self._create_port()
        with self.assertRaises(ValueError):
            port.send_dx7_param(156, 64)
        with self.assertRaises(ValueError):
            port.send_dx7_param(-1, 64)

    def test_send_dx7_param_invalid_value_raises(self):
        port = self._create_port()
        with self.assertRaises(ValueError):
            port.send_dx7_param(10, 128)
        with self.assertRaises(ValueError):
            port.send_dx7_param(10, -1)

    def test_send_dx7_param_algo_boundary(self):
        port = self._create_port(channel=1)
        # algorithm 134 is the DX7 algorithm parameter
        port.send_dx7_param(134, 31)
        sent_msg = port._output.send.call_args[0][0]
        # 134 > 127 -> group 0x01, pp = 6
        expected = (0x43, 0x10, 0x01, 0x06, 0x1F)
        self.assertEqual(sent_msg.data, expected)


class TestSendAlgo(unittest.TestCase):
    """Tests for send_algo helper."""

    def _create_port(self):
        port = MidiPort(channel=1)
        port._output = MagicMock()
        return port

    def test_send_algo_valid(self):
        port = self._create_port()
        port.send_algo(5)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        # algo 5 -> dx7 param 134, value 5
        expected = (0x43, 0x10, 0x01, 0x06, 0x05)
        self.assertEqual(sent_msg.data, expected)

    def test_send_algo_invalid_raises(self):
        port = self._create_port()
        with self.assertRaises(ValueError):
            port.send_algo(32)
        with self.assertRaises(ValueError):
            port.send_algo(-1)


class TestSysExIntegration(unittest.TestCase):
    """Integration-style tests verifying SysEx flow through send_sysex."""

    def _create_port(self):
        port = MidiPort(channel=1)
        port._output = MagicMock()
        return port

    def test_dx7_param_reaches_send_sysex(self):
        port = self._create_port()
        port.send_dx7_param(0, 0)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        # [0x43, 0x10, 0x00, 0x00, 0x00]
        self.assertEqual(sent_msg.data, (0x43, 0x10, 0x00, 0x00, 0x00))

    def test_algo_reaches_send_sysex(self):
        port = self._create_port()
        port.send_algo(31)
        sent_msg = port._output.send.call_args[0][0]
        self.assertEqual(sent_msg.type, "sysex")
        expected = (0x43, 0x10, 0x01, 0x06, 0x1F)
        self.assertEqual(sent_msg.data, expected)

    def test_multiple_sysex_calls(self):
        port = self._create_port()
        port.send_dx7_param(0, 10)
        port.send_dx7_param(155, 127)
        self.assertEqual(port._output.send.call_count, 2)
        first_msg = port._output.send.call_args_list[0][0][0]
        second_msg = port._output.send.call_args_list[1][0][0]
        self.assertEqual(first_msg.data, (0x43, 0x10, 0x00, 0x00, 0x0A))
        self.assertEqual(second_msg.data, (0x43, 0x10, 0x01, 0x1B, 0x7F))


if __name__ == "__main__":
    unittest.main()
