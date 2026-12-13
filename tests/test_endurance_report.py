import pathlib
import sys
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from endurance_report import parse_output, summarize_windows, pick_sensors

class EvidenceTests(unittest.TestCase):
    def test_parse_and_missing_count(self):
        text=("measurement_start_ms=1000\n"
              "window_start_ms=1000 window_end_ms=2000 dispatches=8 wall_seconds=1 wall_GFLOPS=100 gpu_GFLOPS=120\n"
              "measurement_end_ms=2000 total_dispatches=8 measured_seconds=1 wall_GFLOPS=100 gpu_GFLOPS=120\n")
        start,windows,summary=parse_output(text)
        self.assertEqual(start,1000)
        self.assertEqual(summary["total_dispatches"],8)
        with self.assertRaises(ValueError):parse_output(text.replace("total_dispatches=8","total_dispatches=9"))
        with self.assertRaises(ValueError):parse_output(text.replace("gpu_GFLOPS=120","gpu_GFLOPS=nan"))

    def test_coverage_and_scope(self):
        rows=[{"id":str(i),"type":kind,"name":name,"value":v} for i,(kind,name,v) in enumerate([
            ("Temperature","GPU Core",65),("Clock","GPU Core",1800),("Clock","GPU Memory",1750),
            ("Load","GPU Core",95),("Power","GPU PPT",160),("Temperature","GPU Hot Spot",80)])]
        samples=[{"utc_ms":t,"query_ms":20,"sensors":pick_sensors(rows)} for t in (1100,1600,2100,2600)]
        windows=[{"window_start_ms":t,"window_end_ms":t+1000,"wall_GFLOPS":800} for t in (1000,2000)]
        joined,coverage=summarize_windows(windows,samples,1000,3000)
        self.assertTrue(coverage["complete"])
        self.assertEqual(joined[0]["wall_GFLOPS_per_sensor_watt"],5)
        self.assertEqual(joined[0]["telemetry"]["power_w"]["name"],"GPU PPT")
        self.assertFalse(summarize_windows(windows,samples[:1],1000,3000)[1]["complete"])
        for s in samples:s["sensors"].pop("power_w")
        self.assertFalse(summarize_windows(windows,samples,1000,3000)[1]["complete"])

    def test_duplicate_sensor_is_not_guessed(self):
        rows=[{"id":str(i),"type":"Power","name":"GPU PPT","value":100} for i in range(2)]
        self.assertNotIn("power_w",pick_sensors(rows))

if __name__=="__main__":unittest.main()
