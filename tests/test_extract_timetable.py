"""Tests for chunk boundaries, original IDs, and GTFS service-day times.

Run manually after installing requirements.txt:
    python3 -m unittest discover -s tests -p 'test_extract_timetable.py'
"""

import csv
import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from src.data.extract_timetable import extract_timetable, parse_date, time_seconds


STOP_TIME_HEADER = ['trip_id', 'arrival_time', 'departure_time', 'stop_id', 'stop_sequence']


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerows(rows)


class TimetableTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / 'feed.zip'
        self.stations = self.root / 'stations.csv'
        self.trips = self.root / 'trips.csv'
        self.output = self.root / 'timetable.csv'
        write_csv(self.stations, [
            ['stop_id', 'target_station', 'station_stop_id', 'original_stop_id', 'platform_code'],
            ['generated:stop:001', 'Zurich HB', 'parent:001', 'base:001', '03AB'],
            ['002', 'Bern', 'parent:002', 'base:002', '1'],
        ])
        write_csv(self.trips, [
            ['trip_id', 'service_date', 'original_trip_id', 'is_frequency_based'],
            ['0007', '20260917', 'original:7', '0'],
            ['generated:trip:8', '20260917', 'original:8', '1'],
        ])

    def run_extraction(self, rows, chunksize=2):
        text = io.StringIO(newline='')
        csv.writer(text).writerows([STOP_TIME_HEADER] + rows)
        with zipfile.ZipFile(self.archive, 'w') as feed:
            feed.writestr('stop_times.txt', '\ufeff' + text.getvalue())
        with redirect_stdout(io.StringIO()):
            return extract_timetable(self.archive, self.stations, self.trips,
                                     self.output, parse_date('20260917'), chunksize)

    def test_both_filters_original_ids_repeated_visits_and_overnight_times(self):
        summary = self.run_extraction([
            ['0007', '25:10:00', '25:11:00', 'generated:stop:001', '007'],
            ['inactive', '10:00:00', '10:01:00', '002', '1'],
            ['0007', '26:00:00', '26:01:00', 'generated:stop:001', '8'],
            ['0007', '27:00:00', '27:01:00', 'outside_target', '9'],
            ['0007', '', '', '002', '10'],
            ['generated:trip:8', '08:00:00', '08:01:00', '002', '1'],
        ])
        with self.output.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(summary['scanned_rows'], 6)
        self.assertEqual(summary['chunks_read'], 3)
        self.assertEqual(summary['matched_rows'], 4)
        self.assertEqual(summary['frequency_template_rows'], 1)
        self.assertEqual(rows[0]['trip_id'], '0007')
        self.assertEqual(rows[0]['stop_id'], 'generated:stop:001')
        self.assertEqual(rows[0]['original_trip_id'], 'original:7')
        self.assertEqual(rows[0]['original_stop_id'], 'base:001')
        self.assertEqual(rows[0]['stop_sequence'], '007')
        self.assertEqual(rows[0]['platform_code'], '03AB')
        self.assertEqual(rows[0]['arrival_time'], '25:10:00')
        self.assertEqual(rows[0]['arrival_seconds'], '90600')
        self.assertEqual(rows[2]['arrival_seconds'], '')
        self.assertEqual(rows[2]['service_date'], '20260917')
        self.assertEqual(rows[3]['trip_id'], 'generated:trip:8')

    def test_duplicate_key_across_chunks_does_not_replace_output(self):
        self.output.write_text('previous output\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate selected'):
            self.run_extraction([
                ['0007', '10:00:00', '10:01:00', '002', '1'],
                ['0007', '10:00:00', '10:01:00', '002', '01'],
            ], chunksize=1)
        self.assertEqual(self.output.read_text(), 'previous output\n')

    def test_empty_result_has_header(self):
        summary = self.run_extraction([['inactive', '10:00:00', '10:01:00', '002', '1']])
        with self.output.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            self.assertIn('trip_id', reader.fieldnames)
            self.assertEqual(list(reader), [])
        self.assertEqual(summary['matched_rows'], 0)

    def test_wrong_service_date_fails(self):
        write_csv(self.trips, [['trip_id', 'service_date'], ['0007', '20260918']])
        with self.assertRaisesRegex(ValueError, 'service_date=20260917'):
            self.run_extraction([])
        self.assertFalse(self.output.exists())

    def test_duplicate_lookup_ids_fail(self):
        write_csv(self.trips, [
            ['trip_id', 'service_date'], ['0007', '20260917'], ['0007', '20260917'],
        ])
        with self.assertRaisesRegex(ValueError, 'duplicate trip_id'):
            self.run_extraction([])

    def test_time_parsing(self):
        self.assertEqual(time_seconds('24:00:00'), 86400)
        self.assertEqual(time_seconds('7:05:00'), 25500)
        self.assertIsNone(time_seconds(''))
        with self.assertRaises(ValueError):
            time_seconds('24:60:00')


if __name__ == '__main__':
    unittest.main()
