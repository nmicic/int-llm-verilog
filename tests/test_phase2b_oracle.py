import hashlib
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "reference" / "phase2b_config_c_oracle.json"
HEX64 = re.compile(r"^[0-9a-f]{16}$")


class Phase2BOracleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ORACLE.read_bytes()
        cls.contract = json.loads(cls.raw)

    def test_identity_and_configuration(self):
        self.assertEqual(
            hashlib.sha256(self.raw).hexdigest(),
            "013e8b4ef7f291a1fa570603fe3d727475192ee9c810f817bd07d1445e970adc",
        )
        self.assertEqual(
            self.contract["schema"],
            "int-llm-verilog/phase2b-oracle-contract/v1",
        )
        self.assertEqual(
            self.contract["oracle_hash_schema"],
            "int-llm-verilog/training-state-hash/v1",
        )
        self.assertEqual(
            self.contract["configuration"]["spec"],
            "p=12/16,g=2/8,m=24/32,v=30/32",
        )
        self.assertTrue(
            all(
                item["repr"] == "linear"
                for item in self.contract["configuration"]["representation"].values()
            )
        )
        self.assertEqual(self.contract["schedule_steps"], 5000)
        self.assertEqual(self.contract["short_run_steps"], 32)
        for run in ("stop_after_1", "short_run"):
            self.assertEqual(
                self.contract[run]["argv"][0],
                "build/training-oracle/gpt_train_state",
            )

    def assert_event_order(self, events, stop_after):
        expected = [
            ("dataset-parsed", 0),
            ("dataset-shuffled", 0),
            ("initialized", 0),
        ]
        for step in range(1, stop_after + 1):
            expected.extend(
                [
                    ("forward-loss", step),
                    ("backward-gradient", step),
                    ("adam-update", step),
                ]
            )
        expected.append(("run-complete", stop_after))
        self.assertEqual(
            [(event["stage"], event["step"]) for event in events], expected
        )
        self.assertEqual([event["ordinal"] for event in events], list(range(len(events))))

    def test_ordered_one_and_short_runs(self):
        one = self.contract["stop_after_1"]["events"]
        short = self.contract["short_run"]["events"]
        self.assertEqual(len(one), 7)
        self.assertEqual(len(short), 100)
        self.assert_event_order(one, 1)
        self.assert_event_order(short, 32)
        self.assertEqual(one[:6], short[:6])
        self.assertEqual(one[-1]["state_hash"], one[-2]["state_hash"])
        self.assertEqual(one[-1]["state_hash"], "4f248e34782a6160")
        self.assertEqual(short[-1]["state_hash"], "da975cbecc95c003")

    def test_hash_fields_are_canonical(self):
        fields = (
            "event_hash",
            "state_hash",
            "dataset_hash",
            "tokenizer_hash",
            "tokens_hash",
            "params_hash",
            "gradients_hash",
            "adam_m_hash",
            "adam_v_hash",
            "activations_hash",
            "backward_hash",
            "rng_state",
            "beta1_pow_raw",
            "beta2_pow_raw",
            "loss_raw",
            "learning_rate_raw",
        )
        for run in ("stop_after_1", "short_run"):
            for event in self.contract[run]["events"]:
                for field in fields:
                    self.assertRegex(event[field], HEX64, f"{run} {event['ordinal']} {field}")
                self.assertEqual(event["denom_zero"], 0)


if __name__ == "__main__":
    unittest.main()
