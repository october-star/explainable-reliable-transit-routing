"""Tests for quality verdicts, service dates, sequences, and source sampling.

Run manually:
    python3 -m unittest discover -s tests -p 'test_validate_timetable.py'
"""

import csv
import io
import unittest
import zipfile

from src.data.validate_timetable import (
    Checks, SOURCE_TIME_FIELDS, evaluate_rows, index_members, parse_date,
    sample_checks, sequence_checks, source_checks,
)


def visit(trip='train', stop='zrh', station='Z\u00fcrich HB', sequence='1', time='25:00:00'):
    return {'trip_id': trip, 'stop_id': stop, 'stop_sequence': sequence,
            'arrival_time': time, 'departure_time': time, 'service_date': '20260917',
            'service_id': 'active', 'route_id': 'route', 'route_type': '102',
            'target_station': station, 'station_stop_id': f'parent:{stop}',
            'stop_name': station, 'route_short_name': 'IC', 'platform_code': '1'}


def zip_fixture(tables):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as feed:
        for name, rows in tables.items():
            text = io.StringIO(newline='')
            csv.writer(text).writerows(rows)
            feed.writestr(name, text.getvalue())
    buffer.seek(0)
    return zipfile.ZipFile(buffer)


class TimetableValidationTests(unittest.TestCase):
    def test_two_stations_overnight_and_sequence_gaps_pass(self):
        rows = [visit(), visit(stop='bern', station='Bern', sequence='9', time='26:00:00')]
        checks = evaluate_rows(rows, parse_date('20260917'))
        self.assertEqual(checks.verdict, 'PASS')

    def test_missing_platform_is_warning_and_wrong_date_is_failure(self):
        rows = [visit(), visit(stop='bern', station='Bern', sequence='9', time='26:00:00')]
        rows[0]['platform_code'] = ''
        self.assertEqual(evaluate_rows(rows, parse_date('20260917')).verdict, 'WARN')
        rows[0]['service_date'] = '20260918'
        self.assertEqual(evaluate_rows(rows, parse_date('20260917')).verdict, 'FAIL')

    def test_source_order_is_distinct_from_chronology(self):
        checks = Checks()
        sequence_checks([visit(sequence='9', time='26:00:00'), visit()], checks, 'test')
        results = {row['check']: row['status'] for row in checks.rows}
        self.assertEqual(results['test.source_row_order'], 'WARN')
        self.assertEqual(results['test.chronology'], 'PASS')
        checks = Checks()
        sequence_checks([visit(), visit(sequence='9', time='24:00:00')], checks, 'test')
        self.assertEqual(checks.verdict, 'FAIL')

    def test_correct_label_does_not_hide_inactive_original_service(self):
        rows = [visit()]
        with zip_fixture({
            'calendar_dates.txt': [['service_id', 'date', 'exception_type'], ['active', '20260917', '2']],
            'trips.txt': [['trip_id', 'service_id', 'route_id'], ['train', 'active', 'route']],
            'routes.txt': [['route_id', 'route_type', 'route_short_name'], ['route', '102', 'IC']],
            'stops.txt': [['stop_id', 'stop_name', 'location_type', 'parent_station', 'platform_code'],
                          ['zrh', 'Z\u00fcrich HB', '', 'parent:zrh', '1'],
                          ['parent:zrh', 'Z\u00fcrich HB', '1', '', '']],
        }) as feed:
            checks = Checks()
            source_checks(feed, index_members(feed), rows, parse_date('20260917'), checks)
        result = next(row for row in checks.rows if row['check'] == 'original_service_active')
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['affected'], 1)

    def test_seeded_sample_detects_changed_time_and_remains_pending(self):
        rows = [visit(trip=f'train:{index}') for index in range(20)]
        source = [list(SOURCE_TIME_FIELDS)] + [[row[field] for field in SOURCE_TIME_FIELDS] for row in rows]
        selected_samples = []
        for _ in range(2):
            with zip_fixture({'stop_times.txt': source}) as feed:
                checks = Checks()
                sampled, review, original = sample_checks(feed, index_members(feed), rows, 15, 42, 100, checks)
                selected_samples.append(sampled)
                self.assertEqual(len(sampled), 15)
                self.assertEqual(checks.verdict, 'PASS')
                self.assertTrue(all(row['manual_review_status'] == 'PENDING' for row in review))
        self.assertEqual(selected_samples[0], selected_samples[1])
        affected = next(row for row in rows if row['trip_id'] == selected_samples[0][0])
        affected['arrival_time'] = '24:59:00'
        with zip_fixture({'stop_times.txt': source}) as feed:
            checks = Checks()
            sample_checks(feed, index_members(feed), rows, 15, 42, 100, checks)
        self.assertEqual(checks.verdict, 'FAIL')


if __name__ == '__main__':
    unittest.main()
