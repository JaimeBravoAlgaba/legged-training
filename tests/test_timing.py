import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from legged_training.timing import FIELDS, INDEX, Recording, Profiles, analyze, bag_path, read_bag, schema, stats


def fixture(width=66):
    values = np.full((5, len(FIELDS)), np.nan)
    for key, data in {"sequence":[0,1,3,4,0], "stamp_s":np.arange(5)*.01,
                      "cycle_start_monotonic_s":np.arange(5)*.01,
                      "period_ms":[10,11,12,10,10],
                      "estimator_updated":[1,1,1,1,1]}.items():
        if INDEX[key] < width:
            values[:, INDEX[key]] = data
    return Recording("synthetic", width, np.arange(5,dtype=np.int64)*10_000_000, values)


class TimingTest(unittest.TestCase):
    def test_stats(self):
        result = stats([1, 2, 3, np.nan, np.inf])
        self.assertEqual((result["n"],result["missing"],result["p50"],result["p99"]), (3,2,2,3))

    def test_schema(self):
        for width in (48,66,49):
            msg = SimpleNamespace(layout=SimpleNamespace(dim=[SimpleNamespace(label=",".join(FIELDS[:width]))],data_offset=0),
                                  data=np.zeros(width))
            if width == 49:
                with self.assertRaises(ValueError):
                    schema(msg)
            else:
                self.assertEqual(schema(msg),width)

    def test_analysis(self):
        data = analyze(fixture(), 100)
        self.assertEqual(data["summary"]["missing_sequences"], 1)
        self.assertEqual(data["summary"]["sequence_discontinuities"], 1)
        self.assertEqual(data["summary"]["overrun_pct"],40)
        self.assertEqual(data["updates"]["estimator_updated"]["interval_ms"]["n"],2)
        self.assertEqual(data["variables"]["policy_compute_ms"]["missing"],5)

    def test_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Profiles(directory)
            p.save("test",fixture(),start=.01,end=.03,robot="soberano")
            meta,record = p.load("test")
            self.assertEqual(meta["summary"]["samples"],3)
            np.testing.assert_equal(record.values,fixture().values[1:4])
            p.rename("test","new name","go2")
            self.assertEqual(p.metadata("test")["name"],"new name")
            p.delete("test")
            self.assertEqual(p.list(),[])

    def test_zip_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bad.zip"
            with zipfile.ZipFile(path,"w") as archive:
                archive.writestr("../outside.db3",b"bad")
            with self.assertRaises(ValueError):
                with bag_path(path):
                    pass

    def test_rosbag_formats(self):
        try:
            from rosbags.rosbag2 import Writer, StoragePlugin
            from rosbags.typesys import Stores, get_typestore
        except ImportError:
            self.skipTest("rosbags not installed")
        store = get_typestore(Stores.ROS2_HUMBLE)
        msgtype = "std_msgs/msg/Float64MultiArray"
        types = store.types
        for storage in (StoragePlugin.SQLITE3, StoragePlugin.MCAP):
            for width in (48,66):
                with self.subTest(storage=storage,width=width), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)/"bag"
                    record = fixture(width)
                    with Writer(path,version=9,storage_plugin=storage) as writer:
                        conn = writer.add_connection("/debug/timing",msgtype,typestore=store)
                        for i,row in enumerate(record.values):
                            dim = types["std_msgs/msg/MultiArrayDimension"](",".join(FIELDS[:width]),width,width)
                            layout = types["std_msgs/msg/MultiArrayLayout"]([dim],0)
                            msg = types[msgtype](layout,row[:width])
                            writer.write(conn,int(record.receipt_ns[i])+1,store.serialize_cdr(msg,msgtype))
                    result = read_bag(path)
                    self.assertEqual(result.width,width)
                    np.testing.assert_equal(result.values,record.values)
                    standalone = next(p for p in path.iterdir() if p.suffix in (".db3",".mcap"))
                    np.testing.assert_equal(read_bag(standalone).values,record.values)


if __name__ == "__main__":
    unittest.main()
