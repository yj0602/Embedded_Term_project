import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pick_place_sac.student_expanded import ExpandedStudentNetwork, FeatureProfile, expand_sensor_history
from pick_place_sac.student_policy import STUDENT_CONTRACT, StudentNetwork, load_student


class StudentExpansionTests(unittest.TestCase):
    def setUp(self):
        self.profile = FeatureProfile(((.18,.42),(-.12,.12),(.006,.12)),
                                      (-.17453,1.74),(-.055,.55),.04,.008)
        torch.manual_seed(32012)

    def test_warm_start_and_checkpoint_compatibility(self):
        legacy = StudentNetwork(True,"transport12").eval()
        expanded = ExpandedStudentNetwork.from_legacy(legacy,self.profile).eval()
        x = torch.rand(3,12,48)*2-1
        with torch.inference_mode():
            torch.testing.assert_close(legacy(x),expanded(x),rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path1,path2 = root/"legacy.pt",root/"expanded.pt"
            torch.save(dict(contract=STUDENT_CONTRACT, history=True, context=legacy.context,
                            state=legacy.state_dict()),path1)
            torch.save(dict(**expanded.checkpoint_header(),state=expanded.state_dict()),path2)
            predict1,predict2 = load_student(path1),load_student(path2)
            for sensor in x[0,:,:33].numpy():
                np.testing.assert_array_equal(predict1.predict(sensor),predict2.predict(sensor))
            self.assertEqual(predict2.network.profile,self.profile)

    def test_invalid_detection_and_prior_sample(self):
        raw = torch.zeros(1,12,48)
        raw[0,-1,24:26] = .8
        raw[0,-1,28:30] = .1
        raw[0,-1,33:35] = .4
        raw[0,-5,33:35] = .6
        no_detection = expand_sensor_history(raw,self.profile)[0]
        torch.testing.assert_close(no_detection[4:9],torch.zeros(5),rtol=0,atol=0)
        self.assertEqual(float(no_detection[11]),0.)
        raw[0,-2,41] = 1
        raw[0,-1,30] = raw[0,-1,41] = 1
        detected = expand_sensor_history(raw,self.profile)[0]
        self.assertGreater(float(detected[11]),0.)
        self.assertTrue((detected[4:8].abs()>0).all())


if __name__ == "__main__":
    unittest.main()

