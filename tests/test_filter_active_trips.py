"""Unit tests for service-date and rail selection; no external data required.

Run manually from the project root:
    python3 -m unittest discover -s tests -p 'test_filter_active_trips.py'
"""

import csv
import io
import unittest
import zipfile
from contextlib import contextmanager

from src.data.filter_active_trips import (
    RAIL_ROUTE_TYPES, WEEKDAYS, index_members, parse_date, read_feed_info,
    select_services, select_trips,
)


@contextmanager
def fixture_feed(tables):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name, rows in tables.items():
            text = io.StringIO(newline='')
            csv.writer(text).writerows(rows)
            archive.writestr(name, '\ufeff' + text.getvalue())
    buffer.seek(0)
    with zipfile.ZipFile(buffer) as archive:
        yield archive, index_members(archive)


def calendar_row(sid, thursday='1', start='20260917', end='20260917'):
    return [sid, '0', '0', '0', thursday, '0', '0', '0', start, end]


class ActiveRailTripTests(unittest.TestCase):
    def test_calendar_boundaries_weekday_and_exceptions(self):
        tables = {
            'calendar.txt': [
                ['service_id', *WEEKDAYS, 'start_date', 'end_date'],
                calendar_row('keep'), calendar_row('remove'),
                calendar_row('inactive_weekday', thursday='0'),
                calendar_row('future', start='20260918', end='20261001'),
                calendar_row('expired', start='20260901', end='20260916'),
            ],
            'calendar_dates.txt': [
                ['service_id', 'date', 'exception_type'],
                ['remove', '20260917', '2'],
                ['exception_only', '20260917', '1'],
                ['inactive_weekday', '20260917', '1'],
                ['keep', '20260918', '2'],
            ],
        }
        with fixture_feed(tables) as (feed, members):
            active, stats = select_services(feed, members, parse_date('2026-09-17'))
        self.assertEqual(active, {'keep', 'exception_only', 'inactive_weekday'})
        self.assertEqual(stats['weekday'], 'thursday')
        self.assertEqual(stats['base_active_services'], 2)

    def test_exception_only_feed(self):
        with fixture_feed({'calendar_dates.txt': [
            ['service_id', 'date', 'exception_type'], ['added', '20260917', '1'],
        ]}) as (feed, members):
            active, _ = select_services(feed, members, parse_date('20260917'))
        self.assertEqual(active, {'added'})

    def test_duplicate_and_conflicting_exceptions_fail(self):
        for second_kind in ('1', '2'):
            with self.subTest(second_kind=second_kind):
                with fixture_feed({'calendar_dates.txt': [
                    ['service_id', 'date', 'exception_type'],
                    ['same', '20260917', '1'], ['same', '20260917', second_kind],
                ]}) as (feed, members):
                    with self.assertRaisesRegex(ValueError, 'Duplicate or conflicting'):
                        select_services(feed, members, parse_date('20260917'))

    def test_route_codes_and_active_services_both_required(self):
        types = (2, 100, 101, 102, 103, 105, 106, 109, 116, 117, 401, 700, 900, 1400)
        tables = {
            'routes.txt': [['route_id', 'route_type', 'route_short_name']] +
                          [[f'r{code}', str(code), 'IC'] for code in types],
            'trips.txt': [['trip_id', 'service_id', 'route_id']] +
                         [[f't{code}', 'active', f'r{code}'] for code in types] +
                         [['inactive_rail', 'inactive', 'r102']],
            'frequencies.txt': [['trip_id'], ['t109']],
        }
        with fixture_feed(tables) as (feed, members):
            rows, stats = select_trips(feed, members, {'active'}, parse_date('20260917'), RAIL_ROUTE_TYPES)
        self.assertEqual({row['trip_id'] for row in rows},
                         {f't{code}' for code in types if code in RAIL_ROUTE_TYPES})
        self.assertEqual(stats['active_excluded_route_type_trip_records'], 4)
        self.assertEqual(stats['frequency_based_rail_trip_records'], 1)
        self.assertEqual(next(row for row in rows if row['trip_id'] == 't109')['is_frequency_based'], '1')

    def test_unknown_route_on_active_trip_fails(self):
        with fixture_feed({
            'routes.txt': [['route_id', 'route_type']],
            'trips.txt': [['trip_id', 'service_id', 'route_id'], ['trip', 'active', 'missing']],
        }) as (feed, members):
            with self.assertRaisesRegex(ValueError, 'unknown route_id'):
                select_trips(feed, members, {'active'}, parse_date('20260917'), RAIL_ROUTE_TYPES)

    def test_date_outside_feed_coverage_fails(self):
        with fixture_feed({'feed_info.txt': [
            ['feed_start_date', 'feed_end_date'], ['20251214', '20261212'],
        ]}) as (feed, members):
            with self.assertRaisesRegex(ValueError, 'outside feed coverage'):
                read_feed_info(feed, members, parse_date('20261213'))


if __name__ == '__main__':
    unittest.main()
