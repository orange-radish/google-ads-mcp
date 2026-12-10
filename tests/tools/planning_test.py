# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test cases for the Keyword Planner (planning) tools."""

import datetime
import unittest
from unittest.mock import MagicMock, patch

from fastmcp.exceptions import ToolError

from ads_mcp.tools import planning

from google.ads.googleads.v26.common.types import criteria
from google.ads.googleads.v26.common.types import keyword_plan_common
from google.ads.googleads.v26.enums.types import keyword_match_type
from google.ads.googleads.v26.enums.types import keyword_plan_competition_level
from google.ads.googleads.v26.enums.types import keyword_plan_network
from google.ads.googleads.v26.enums.types import month_of_year
from google.ads.googleads.v26.services.types import geo_target_constant_service
from google.ads.googleads.v26.services.types import keyword_plan_idea_service
from google.ads.googleads.v26.resources.types import geo_target_constant

# Real v26 types (the library's default version), so that request construction in the tools is genuinely
# exercised rather than being absorbed by a MagicMock.
_TYPES = {
    "GenerateKeywordIdeasRequest": (
        keyword_plan_idea_service.GenerateKeywordIdeasRequest
    ),
    "GenerateKeywordHistoricalMetricsRequest": (
        keyword_plan_idea_service.GenerateKeywordHistoricalMetricsRequest
    ),
    "GenerateKeywordForecastMetricsRequest": (
        keyword_plan_idea_service.GenerateKeywordForecastMetricsRequest
    ),
    "ForecastAdGroup": keyword_plan_idea_service.ForecastAdGroup,
    "SuggestGeoTargetConstantsRequest": (
        geo_target_constant_service.SuggestGeoTargetConstantsRequest
    ),
    "KeywordInfo": criteria.KeywordInfo,
    "KeywordPlanNetworkEnum": keyword_plan_network.KeywordPlanNetworkEnum,
    "KeywordMatchTypeEnum": keyword_match_type.KeywordMatchTypeEnum,
    "MonthOfYearEnum": month_of_year.MonthOfYearEnum,
}

_COMPETITION = (
    keyword_plan_competition_level.KeywordPlanCompetitionLevelEnum.KeywordPlanCompetitionLevel
)
_MATCH_TYPE = keyword_match_type.KeywordMatchTypeEnum.KeywordMatchType
_MONTH = month_of_year.MonthOfYearEnum.MonthOfYear
_NETWORK = keyword_plan_network.KeywordPlanNetworkEnum.KeywordPlanNetwork


def _fake_get_type(type_name):
    """Stands in for `GoogleAdsClient.get_type`, returning real v26 types."""
    return _TYPES[type_name]()


def _idea(text, avg_monthly_searches, monthly_volumes=None):
    """Builds a GenerateKeywordIdeaResult for use in a fake response."""
    metrics = keyword_plan_common.KeywordPlanHistoricalMetrics(
        avg_monthly_searches=avg_monthly_searches,
        competition=_COMPETITION.MEDIUM,
        competition_index=42,
        low_top_of_page_bid_micros=1_100_000,
        high_top_of_page_bid_micros=4_300_000,
        monthly_search_volumes=[
            keyword_plan_common.MonthlySearchVolume(
                year=year, month=month, monthly_searches=searches
            )
            for year, month, searches in (monthly_volumes or [])
        ],
    )
    return keyword_plan_idea_service.GenerateKeywordIdeaResult(
        text=text, keyword_idea_metrics=metrics
    )


def _google_ads_exception(message="Invalid argument"):
    """Builds a GoogleAdsException carrying a single error message."""
    from google.ads.googleads.errors import GoogleAdsException

    error = MagicMock()
    error.message = message
    failure = MagicMock()
    failure.errors = [error]

    exception = GoogleAdsException(
        MagicMock(), MagicMock(), MagicMock(), MagicMock()
    )
    exception.failure = failure
    exception.request_id = "req-123"
    return exception


def _quota_exception(
    retry_seconds=None, quota_error_name="RESOURCE_TEMPORARILY_EXHAUSTED"
):
    """Builds a GoogleAdsException for a Keyword Planner quota error."""
    from google.ads.googleads.errors import GoogleAdsException
    from google.ads.googleads.v26.errors.types import errors as ads_errors
    from google.ads.googleads.v26.errors.types import quota_error

    details = ads_errors.ErrorDetails()
    if retry_seconds is not None:
        details.quota_error_details.retry_delay = datetime.timedelta(
            seconds=retry_seconds
        )
    failure = ads_errors.GoogleAdsFailure(
        errors=[
            ads_errors.GoogleAdsError(
                error_code=ads_errors.ErrorCode(
                    quota_error=quota_error.QuotaErrorEnum.QuotaError[
                        quota_error_name
                    ]
                ),
                message="Too many requests",
                details=details,
            )
        ]
    )
    exception = GoogleAdsException(
        MagicMock(), MagicMock(), failure, "req-quota"
    )
    return exception


class PlanningToolsTestCase(unittest.TestCase):
    """Base class wiring up the shared type/service patches."""

    def setUp(self):
        super().setUp()
        self.service = MagicMock()
        self.client = MagicMock()
        self.client.get_type.side_effect = _fake_get_type

        client_patcher = patch(
            "ads_mcp.utils.get_googleads_client", return_value=self.client
        )
        service_patcher = patch(
            "ads_mcp.utils.get_googleads_service_from_client",
            return_value=self.service,
        )
        self.mock_get_client = client_patcher.start()
        self.mock_get_service = service_patcher.start()
        self.addCleanup(client_patcher.stop)
        self.addCleanup(service_patcher.stop)

        # A fake clock: sleeping advances it, so throttling and retries are
        # observable without slowing the tests down.
        self.now = 1000.0
        self.sleeps = []

        def fake_sleep(seconds):
            self.sleeps.append(seconds)
            self.now += seconds

        time_patchers = [
            patch.object(planning, "_sleep", side_effect=fake_sleep),
            patch.object(planning, "_monotonic", side_effect=lambda: self.now),
            patch.dict(planning._next_call_at, clear=True),
        ]
        for patcher in time_patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def ideas_request(self):
        """Returns the request the tool passed to generate_keyword_ideas."""
        self.service.generate_keyword_ideas.assert_called_once()
        return self.service.generate_keyword_ideas.call_args.kwargs["request"]

    def historical_request(self):
        """Returns the request passed to generate_keyword_historical_metrics."""
        self.service.generate_keyword_historical_metrics.assert_called_once()
        return (
            self.service.generate_keyword_historical_metrics.call_args.kwargs[
                "request"
            ]
        )

    def forecast_request(self):
        """Returns the request passed to generate_keyword_forecast_metrics."""
        self.service.generate_keyword_forecast_metrics.assert_called_once()
        return self.service.generate_keyword_forecast_metrics.call_args.kwargs[
            "request"
        ]

    def set_ideas_response(self, results):
        self.service.generate_keyword_ideas.return_value = (
            keyword_plan_idea_service.GenerateKeywordIdeaResponse(
                results=results
            )
        )

    def set_historical_response(self, results):
        self.service.generate_keyword_historical_metrics.return_value = (
            keyword_plan_idea_service.GenerateKeywordHistoricalMetricsResponse(
                results=results
            )
        )

    def set_forecast_response(self, **metrics):
        self.service.generate_keyword_forecast_metrics.return_value = (
            keyword_plan_idea_service.GenerateKeywordForecastMetricsResponse(
                campaign_forecast_metrics=(
                    keyword_plan_idea_service.KeywordForecastMetrics(**metrics)
                )
            )
        )


class TestGenerateKeywordIdeas(PlanningToolsTestCase):
    """Test cases for the generate_keyword_ideas tool."""

    def test_keyword_seed(self):
        """Keywords alone map to the keyword_seed oneof."""
        self.set_ideas_response([])

        planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=["estate planning"]
        )

        request = self.ideas_request()
        self.assertEqual(request.customer_id, "1234567890")
        self.assertEqual(
            list(request.keyword_seed.keywords), ["estate planning"]
        )
        self.assertEqual(
            keyword_plan_idea_service.GenerateKeywordIdeasRequest.pb(
                request
            ).WhichOneof("seed"),
            "keyword_seed",
        )
        self.assertEqual(request.page_size, planning._MAX_PAGE_SIZE)
        self.assertEqual(request.keyword_plan_network, _NETWORK.GOOGLE_SEARCH)

    def test_keyword_and_url_seed(self):
        """Keywords plus a page URL map to the keyword_and_url_seed oneof."""
        self.set_ideas_response([])

        planning.generate_keyword_ideas(
            customer_id="1234567890",
            keywords=["living trust"],
            page_url="https://example.com/estate-planning",
        )

        request = self.ideas_request()
        self.assertEqual(
            request.keyword_and_url_seed.url,
            "https://example.com/estate-planning",
        )
        self.assertEqual(
            list(request.keyword_and_url_seed.keywords), ["living trust"]
        )

    def test_url_seed(self):
        """A page URL alone maps to the url_seed oneof."""
        self.set_ideas_response([])

        planning.generate_keyword_ideas(
            customer_id="1234567890", page_url="https://example.com/draft"
        )

        self.assertEqual(
            self.ideas_request().url_seed.url, "https://example.com/draft"
        )

    def test_site_seed(self):
        """A site alone maps to the site_seed oneof."""
        self.set_ideas_response([])

        planning.generate_keyword_ideas(
            customer_id="1234567890", site="example.com"
        )

        self.assertEqual(self.ideas_request().site_seed.site, "example.com")

    def test_no_seed_raises(self):
        """Omitting every seed is an error."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_ideas(customer_id="1234567890")

        self.assertIn("at least one seed", str(context.exception))
        self.service.generate_keyword_ideas.assert_not_called()

    def test_site_with_keywords_raises(self):
        """`site` cannot be combined with the other seeds."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_ideas(
                customer_id="1234567890",
                keywords=["wills"],
                site="example.com",
            )

        self.assertIn("cannot be combined", str(context.exception))

    def test_site_with_page_url_raises(self):
        """`site` cannot be combined with `page_url` either."""
        with self.assertRaises(ToolError):
            planning.generate_keyword_ideas(
                customer_id="1234567890",
                page_url="https://example.com/a",
                site="example.com",
            )

    def test_resource_name_normalization(self):
        """Bare ids are expanded into full resource names."""
        self.set_ideas_response([])

        planning.generate_keyword_ideas(
            customer_id="1234567890",
            keywords=["wills"],
            language="1000",
            geo_target_constants=["21137", "geoTargetConstants/2840"],
        )

        request = self.ideas_request()
        self.assertEqual(request.language, "languageConstants/1000")
        self.assertEqual(
            list(request.geo_target_constants),
            ["geoTargetConstants/21137", "geoTargetConstants/2840"],
        )

    def test_invalid_network_raises(self):
        """An unknown keyword plan network is reported as a ToolError."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_ideas(
                customer_id="1234567890",
                keywords=["wills"],
                keyword_plan_network="BING",
            )

        self.assertIn("Invalid keyword_plan_network", str(context.exception))
        self.assertIn("GOOGLE_SEARCH", str(context.exception))

    def test_results_sorted_and_limited(self):
        """Ideas are sorted by search volume and truncated to `limit`."""
        self.set_ideas_response(
            [_idea("low", 100), _idea("high", 9000), _idea("mid", 500)]
        )

        result = planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=["wills"], limit=2
        )

        self.assertEqual(result["total_ideas"], 3)
        self.assertEqual(result["returned_ideas"], 2)
        self.assertEqual(
            [idea["text"] for idea in result["ideas"]], ["high", "mid"]
        )
        self.assertEqual(result["ideas"][0]["avg_monthly_searches"], 9000)
        self.assertEqual(result["ideas"][0]["competition"], "MEDIUM")
        self.assertEqual(result["ideas"][0]["competition_index"], 42)
        self.assertEqual(
            result["ideas"][0]["low_top_of_page_bid_micros"], 1_100_000
        )
        self.assertEqual(
            result["ideas"][0]["high_top_of_page_bid_micros"], 4_300_000
        )

    def test_monthly_volumes_omitted_by_default(self):
        """Monthly volumes stay out of the response unless asked for."""
        self.set_ideas_response(
            [_idea("wills", 900, [(2025, _MONTH.JULY, 12100)])]
        )

        result = planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=["wills"]
        )

        self.assertNotIn("monthly_search_volumes", result["ideas"][0])

    def test_monthly_volumes_included_when_requested(self):
        """Monthly volumes are compacted into a YYYY-MM keyed dict."""
        self.set_ideas_response(
            [
                _idea(
                    "wills",
                    900,
                    [(2025, _MONTH.JULY, 12100), (2025, _MONTH.AUGUST, 8100)],
                )
            ]
        )

        result = planning.generate_keyword_ideas(
            customer_id="1234567890",
            keywords=["wills"],
            include_monthly_search_volumes=True,
        )

        self.assertEqual(
            result["ideas"][0]["monthly_search_volumes"],
            {"2025-07": 12100, "2025-08": 8100},
        )

    def test_only_the_first_page_is_fetched(self):
        """The pager is read by attribute so no extra pages are requested."""
        pager = MagicMock()
        pager.results = [_idea("wills", 900)]
        pager.total_size = 1
        pager.__iter__ = MagicMock(
            side_effect=AssertionError("pager must not be iterated")
        )
        self.service.generate_keyword_ideas.return_value = pager

        result = planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=["wills"]
        )

        self.assertEqual(result["total_ideas"], 1)

    def test_google_ads_exception(self):
        """API failures surface as a ToolError with the request id."""
        self.service.generate_keyword_ideas.side_effect = _google_ads_exception(
            "Keyword planner is unavailable"
        )

        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_ideas(
                customer_id="1234567890", keywords=["wills"]
            )

        self.assertIn(
            "Google Ads API Error: Keyword planner is unavailable",
            str(context.exception),
        )
        self.assertIn("Request ID: req-123", str(context.exception))


class TestGenerateKeywordHistoricalMetrics(PlanningToolsTestCase):
    """Test cases for the generate_keyword_historical_metrics tool."""

    def test_request_fields(self):
        """Keywords, network and normalized resources land on the request."""
        self.set_historical_response([])

        planning.generate_keyword_historical_metrics(
            customer_id="1234567890",
            keywords=["estate planning", "living trust"],
            language="1000",
            geo_target_constants=["21137"],
            keyword_plan_network="GOOGLE_SEARCH_AND_PARTNERS",
        )

        request = self.historical_request()
        self.assertEqual(
            list(request.keywords), ["estate planning", "living trust"]
        )
        self.assertEqual(request.language, "languageConstants/1000")
        self.assertEqual(
            list(request.geo_target_constants), ["geoTargetConstants/21137"]
        )
        self.assertEqual(
            request.keyword_plan_network, _NETWORK.GOOGLE_SEARCH_AND_PARTNERS
        )
        self.assertTrue(request.historical_metrics_options.include_average_cpc)

    def test_empty_keywords_raises(self):
        """At least one keyword is required."""
        with self.assertRaises(ToolError):
            planning.generate_keyword_historical_metrics(
                customer_id="1234567890", keywords=[]
            )

    def test_year_month_range_uses_offset_enum(self):
        """Months are set by enum name, not by the calendar month number."""
        self.set_historical_response([])

        planning.generate_keyword_historical_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            start_year_month="2025-01",
            end_year_month="2025-12",
        )

        year_month_range = (
            self.historical_request().historical_metrics_options.year_month_range
        )
        self.assertEqual(year_month_range.start.year, 2025)
        self.assertEqual(year_month_range.start.month, _MONTH.JANUARY)
        # JANUARY is 2 in the MonthOfYear enum: a naive month=1 would be
        # UNKNOWN.
        self.assertEqual(year_month_range.start.month.value, 2)
        self.assertNotEqual(year_month_range.start.month, _MONTH.UNKNOWN)
        self.assertEqual(year_month_range.end.month, _MONTH.DECEMBER)
        self.assertEqual(year_month_range.end.month.value, 13)

    def test_partial_year_month_range_raises(self):
        """A start without an end (or vice versa) is rejected."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_historical_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                start_year_month="2025-01",
            )

        self.assertIn("both be provided", str(context.exception))

    def test_malformed_year_month_raises(self):
        """A year-month that is not YYYY-MM is rejected."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_historical_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                start_year_month="January 2025",
                end_year_month="2025-12",
            )

        self.assertIn("YYYY-MM", str(context.exception))

    def test_output_shape(self):
        """Close variants, metrics and average CPC are all reported."""
        metrics = keyword_plan_common.KeywordPlanHistoricalMetrics(
            avg_monthly_searches=5400,
            competition=_COMPETITION.HIGH,
            competition_index=88,
            low_top_of_page_bid_micros=2_000_000,
            high_top_of_page_bid_micros=9_500_000,
            average_cpc_micros=3_250_000,
        )
        self.set_historical_response(
            [
                keyword_plan_idea_service.GenerateKeywordHistoricalMetricsResult(
                    text="estate planning",
                    close_variants=["estate plan"],
                    keyword_metrics=metrics,
                ),
                keyword_plan_idea_service.GenerateKeywordHistoricalMetricsResult(
                    text="living trust", keyword_metrics=metrics
                ),
            ]
        )

        results = planning.generate_keyword_historical_metrics(
            customer_id="1234567890",
            keywords=["estate planning", "living trust"],
        )

        self.assertEqual(
            results[0],
            {
                "text": "estate planning",
                "close_variants": ["estate plan"],
                "avg_monthly_searches": 5400,
                "competition": "HIGH",
                "competition_index": 88,
                "low_top_of_page_bid_micros": 2_000_000,
                "high_top_of_page_bid_micros": 9_500_000,
                "average_cpc_micros": 3_250_000,
            },
        )
        # close_variants is omitted entirely when the API returns none.
        self.assertNotIn("close_variants", results[1])

    def test_average_cpc_can_be_disabled(self):
        """Turning off average CPC drops it from request and response."""
        metrics = keyword_plan_common.KeywordPlanHistoricalMetrics(
            avg_monthly_searches=10
        )
        self.set_historical_response(
            [
                keyword_plan_idea_service.GenerateKeywordHistoricalMetricsResult(
                    text="wills", keyword_metrics=metrics
                )
            ]
        )

        results = planning.generate_keyword_historical_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            include_average_cpc=False,
        )

        self.assertFalse(
            self.historical_request().historical_metrics_options.include_average_cpc
        )
        self.assertNotIn("average_cpc_micros", results[0])


class TestGenerateKeywordForecastMetrics(PlanningToolsTestCase):
    """Test cases for the generate_keyword_forecast_metrics tool."""

    def test_single_ad_group_holds_all_keywords(self):
        """All keywords go into one ad group with the requested match type."""
        self.set_forecast_response(clicks=100.0)

        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["estate planning", "living trust"],
            match_type="PHRASE",
            daily_budget_micros=50_000_000,
        )

        campaign = self.forecast_request().campaign
        self.assertEqual(len(campaign.ad_groups), 1)
        keywords = campaign.ad_groups[0].keywords
        self.assertEqual(
            [keyword.text for keyword in keywords],
            ["estate planning", "living trust"],
        )
        self.assertTrue(
            all(
                keyword.match_type == _MATCH_TYPE.PHRASE for keyword in keywords
            )
        )

    def test_empty_keywords_raises(self):
        """At least one keyword is required."""
        with self.assertRaises(ToolError):
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=[],
                daily_budget_micros=50_000_000,
            )

    def test_invalid_match_type_raises(self):
        """An unknown match type is reported as a ToolError."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                match_type="MODIFIED_BROAD",
                daily_budget_micros=50_000_000,
            )

        self.assertIn("Invalid match_type", str(context.exception))

    def test_default_forecast_period(self):
        """The period defaults to two days out through 30 days later."""
        self.set_forecast_response(clicks=1.0)

        result = planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
        )

        expected_start = datetime.date.today() + datetime.timedelta(days=2)
        expected_end = expected_start + datetime.timedelta(days=30)

        forecast_period = self.forecast_request().forecast_period
        self.assertEqual(forecast_period.start_date, expected_start.isoformat())
        self.assertEqual(forecast_period.end_date, expected_end.isoformat())
        self.assertEqual(
            result["forecast_period"],
            {
                "start_date": expected_start.isoformat(),
                "end_date": expected_end.isoformat(),
            },
        )

    def test_explicit_start_date_defaults_end_date(self):
        """An explicit start date still gets a 30 day default window."""
        self.set_forecast_response(clicks=1.0)

        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
            start_date="2026-03-01",
        )

        forecast_period = self.forecast_request().forecast_period
        self.assertEqual(forecast_period.start_date, "2026-03-01")
        self.assertEqual(forecast_period.end_date, "2026-03-31")

    def test_malformed_start_date_raises(self):
        """A start date that is not YYYY-MM-DD is rejected."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                daily_budget_micros=50_000_000,
                start_date="March 2026",
            )

        self.assertIn("YYYY-MM-DD", str(context.exception))

    def test_maximize_clicks_strategy(self):
        """MAXIMIZE_CLICKS maps the budget and the optional bid ceiling."""
        self.set_forecast_response(clicks=1.0)

        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
            max_cpc_bid_micros=3_000_000,
        )

        strategy = self.forecast_request().campaign.bidding_strategy
        self.assertEqual(
            keyword_plan_idea_service.CampaignToForecast.CampaignBiddingStrategy.pb(
                strategy
            ).WhichOneof(
                "bidding_strategy"
            ),
            "maximize_clicks_bidding_strategy",
        )
        self.assertEqual(
            strategy.maximize_clicks_bidding_strategy.daily_target_spend_micros,
            50_000_000,
        )
        self.assertEqual(
            strategy.maximize_clicks_bidding_strategy.max_cpc_bid_ceiling_micros,
            3_000_000,
        )

    def test_maximize_clicks_requires_budget(self):
        """MAXIMIZE_CLICKS without a budget is an error."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890", keywords=["wills"]
            )

        self.assertIn("daily_budget_micros", str(context.exception))
        self.service.generate_keyword_forecast_metrics.assert_not_called()

    def test_maximize_conversions_strategy(self):
        """MAXIMIZE_CONVERSIONS maps the budget onto its own oneof field."""
        self.set_forecast_response(clicks=1.0)

        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            bidding_strategy="MAXIMIZE_CONVERSIONS",
            daily_budget_micros=75_000_000,
        )

        strategy = self.forecast_request().campaign.bidding_strategy
        self.assertEqual(
            strategy.maximize_conversions_bidding_strategy.daily_target_spend_micros,
            75_000_000,
        )

    def test_maximize_conversions_requires_budget(self):
        """MAXIMIZE_CONVERSIONS without a budget is an error."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                bidding_strategy="MAXIMIZE_CONVERSIONS",
            )

        self.assertIn("daily_budget_micros", str(context.exception))

    def test_manual_cpc_strategy(self):
        """MANUAL_CPC maps the bid and the optional daily budget."""
        self.set_forecast_response(clicks=1.0)

        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            bidding_strategy="MANUAL_CPC",
            max_cpc_bid_micros=2_500_000,
            daily_budget_micros=40_000_000,
        )

        strategy = self.forecast_request().campaign.bidding_strategy
        self.assertEqual(
            strategy.manual_cpc_bidding_strategy.max_cpc_bid_micros, 2_500_000
        )
        self.assertEqual(
            strategy.manual_cpc_bidding_strategy.daily_budget_micros,
            40_000_000,
        )

    def test_manual_cpc_requires_max_cpc_bid(self):
        """MANUAL_CPC without a bid is an error."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                bidding_strategy="MANUAL_CPC",
            )

        self.assertIn("max_cpc_bid_micros", str(context.exception))

    def test_invalid_bidding_strategy_raises(self):
        """An unknown bidding strategy is reported as a ToolError."""
        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                bidding_strategy="TARGET_ROAS",
                daily_budget_micros=50_000_000,
            )

        self.assertIn("Invalid bidding_strategy", str(context.exception))

    def test_targeting_and_currency(self):
        """Language, geo targets and currency land on the request."""
        self.set_forecast_response(clicks=1.0)

        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
            language="1000",
            geo_target_constants=["21137"],
            currency_code="USD",
        )

        request = self.forecast_request()
        self.assertEqual(request.currency_code, "USD")
        self.assertEqual(
            list(request.campaign.language_constants),
            ["languageConstants/1000"],
        )
        self.assertEqual(
            list(request.campaign.geo_target_constants),
            ["geoTargetConstants/21137"],
        )

    def test_output_shape(self):
        """Campaign level totals are returned as raw micros."""
        self.set_forecast_response(
            clicks=1234.5,
            cost_micros=98_765_000,
            average_cpc_micros=80_000,
            conversions=12.5,
            average_cpa_micros=7_900_000,
        )

        result = planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
            start_date="2026-03-01",
            end_date="2026-03-31",
        )

        self.assertEqual(
            result,
            {
                "forecast_period": {
                    "start_date": "2026-03-01",
                    "end_date": "2026-03-31",
                },
                "clicks": 1234.5,
                "cost_micros": 98_765_000,
                "average_cpc_micros": 80_000,
                "conversions": 12.5,
                "average_cpa_micros": 7_900_000,
            },
        )

    def test_google_ads_exception(self):
        """API failures surface as a ToolError."""
        self.service.generate_keyword_forecast_metrics.side_effect = (
            _google_ads_exception("Forecast period is in the past")
        )

        with self.assertRaises(ToolError) as context:
            planning.generate_keyword_forecast_metrics(
                customer_id="1234567890",
                keywords=["wills"],
                daily_budget_micros=50_000_000,
            )

        self.assertIn(
            "Google Ads API Error: Forecast period is in the past",
            str(context.exception),
        )


class TestSuggestGeoTargetConstants(PlanningToolsTestCase):
    """Test cases for the suggest_geo_target_constants tool."""

    def _set_response(self, suggestions):
        self.service.suggest_geo_target_constants.return_value = (
            geo_target_constant_service.SuggestGeoTargetConstantsResponse(
                geo_target_constant_suggestions=suggestions
            )
        )

    def test_request_fields(self):
        """Location names, locale and country code land on the request."""
        self._set_response([])

        planning.suggest_geo_target_constants(
            location_names=["California", "San Diego"],
            locale="en",
            country_code="US",
        )

        self.service.suggest_geo_target_constants.assert_called_once()
        request = self.service.suggest_geo_target_constants.call_args.kwargs[
            "request"
        ]
        self.assertEqual(
            list(request.location_names.names), ["California", "San Diego"]
        )
        self.assertEqual(request.locale, "en")
        self.assertEqual(request.country_code, "US")
        # No customer id is involved in this request.
        self.assertFalse(hasattr(request, "customer_id"))

    def test_empty_location_names_raises(self):
        """At least one location name is required."""
        with self.assertRaises(ToolError):
            planning.suggest_geo_target_constants(location_names=[])

    def test_response_mapping(self):
        """Suggestions are flattened into plain dicts."""
        self._set_response(
            [
                geo_target_constant_service.GeoTargetConstantSuggestion(
                    search_term="California",
                    reach=39000000,
                    geo_target_constant=geo_target_constant.GeoTargetConstant(
                        resource_name="geoTargetConstants/21137",
                        id=21137,
                        name="California",
                        country_code="US",
                        target_type="State",
                        canonical_name="California,United States",
                    ),
                )
            ]
        )

        results = planning.suggest_geo_target_constants(
            location_names=["California"]
        )

        self.assertEqual(
            results,
            [
                {
                    "search_term": "California",
                    "resource_name": "geoTargetConstants/21137",
                    "id": 21137,
                    "name": "California",
                    "country_code": "US",
                    "target_type": "State",
                    "canonical_name": "California,United States",
                    "reach": 39000000,
                }
            ],
        )

    def test_google_ads_exception(self):
        """API failures surface as a ToolError."""
        self.service.suggest_geo_target_constants.side_effect = (
            _google_ads_exception("Invalid country code")
        )

        with self.assertRaises(ToolError) as context:
            planning.suggest_geo_target_constants(
                location_names=["California"], country_code="ZZ"
            )

        self.assertIn(
            "Google Ads API Error: Invalid country code", str(context.exception)
        )


class TestCustomerIdHandling(PlanningToolsTestCase):
    """Customer ids are cleaned and login_customer_id reaches the service."""

    def _calls(self):
        self.set_ideas_response([])
        self.set_historical_response([])
        self.set_forecast_response()
        return [
            (
                lambda **kw: planning.generate_keyword_ideas(
                    keywords=["wills"], **kw
                ),
                self.ideas_request,
            ),
            (
                lambda **kw: planning.generate_keyword_historical_metrics(
                    keywords=["wills"], **kw
                ),
                self.historical_request,
            ),
            (
                lambda **kw: planning.generate_keyword_forecast_metrics(
                    keywords=["wills"], daily_budget_micros=50_000_000, **kw
                ),
                self.forecast_request,
            ),
        ]

    def test_customer_id_is_cleaned(self):
        """Hyphenated and integer customer ids are normalized to digits."""
        for customer_id in ("123-456-7890", 1234567890):
            for call, get_request in self._calls():
                with self.subTest(customer_id=customer_id, call=get_request):
                    self.service.reset_mock()
                    call(customer_id=customer_id)
                    self.assertEqual(get_request().customer_id, "1234567890")

    def test_login_customer_id_passed_to_service(self):
        """login_customer_id is forwarded when building the client."""
        for call, get_request in self._calls():
            with self.subTest(call=get_request):
                self.mock_get_client.reset_mock()
                call(customer_id="1234567890", login_customer_id="9876543210")
                self.mock_get_client.assert_called_once_with(
                    login_customer_id="9876543210"
                )
                self.mock_get_service.assert_called_with(
                    self.client, "KeywordPlanIdeaService"
                )

    def test_login_customer_id_defaults_to_none(self):
        """Without login_customer_id, None is passed so env vars still apply."""
        for call, get_request in self._calls():
            with self.subTest(call=get_request):
                self.mock_get_client.reset_mock()
                call(customer_id="1234567890")
                self.mock_get_client.assert_called_once_with(
                    login_customer_id=None
                )


class TestMissingMetrics(PlanningToolsTestCase):
    """Metrics the API did not return are reported as None, not 0."""

    def test_idea_without_metrics_reports_none_and_sorts_last(self):
        empty = keyword_plan_idea_service.GenerateKeywordIdeaResult(
            text="no data",
            keyword_idea_metrics=keyword_plan_common.KeywordPlanHistoricalMetrics(),
        )
        self.set_ideas_response([empty, _idea("some", 10)])

        result = planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=["wills"]
        )

        self.assertEqual(
            [idea["text"] for idea in result["ideas"]], ["some", "no data"]
        )
        self.assertEqual(
            result["ideas"][1],
            {
                "text": "no data",
                "avg_monthly_searches": None,
                "competition": None,
                "competition_index": None,
                "low_top_of_page_bid_micros": None,
                "high_top_of_page_bid_micros": None,
            },
        )

    def test_real_zero_is_kept(self):
        metrics = keyword_plan_common.KeywordPlanHistoricalMetrics(
            avg_monthly_searches=0, competition_index=0
        )
        self.set_historical_response(
            [
                keyword_plan_idea_service.GenerateKeywordHistoricalMetricsResult(
                    text="rare", keyword_metrics=metrics
                )
            ]
        )

        [row] = planning.generate_keyword_historical_metrics(
            customer_id="1234567890", keywords=["rare"]
        )

        self.assertEqual(row["avg_monthly_searches"], 0)
        self.assertEqual(row["competition_index"], 0)
        self.assertIsNone(row["average_cpc_micros"])

    def test_forecast_lists_unavailable_metrics(self):
        """A MAXIMIZE_CLICKS forecast has no conversions; it is not 0."""
        self.set_forecast_response(
            clicks=120.0,
            cost_micros=1_500_000_000,
            average_cpc_micros=12_500_000,
        )

        result = planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
            start_date="2027-03-01",
        )

        self.assertEqual(result["clicks"], 120.0)
        self.assertNotIn("conversions", result)
        self.assertNotIn("average_cpa_micros", result)
        self.assertEqual(
            result["unavailable_metrics"], ["conversions", "average_cpa_micros"]
        )

    def test_total_ideas_uses_api_total(self):
        """total_ideas reports the API's total, not just the fetched page."""
        self.service.generate_keyword_ideas.return_value = (
            keyword_plan_idea_service.GenerateKeywordIdeaResponse(
                results=[_idea("a", 1), _idea("b", 2)], total_size=25000
            )
        )

        result = planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=["wills"], limit=1
        )

        self.assertEqual(result["total_ideas"], 25000)
        self.assertEqual(result["fetched_ideas"], 2)
        self.assertEqual(result["returned_ideas"], 1)


class TestRequestLimits(PlanningToolsTestCase):
    """Documented API limits are checked before any API call."""

    def test_too_many_seed_keywords(self):
        with self.assertRaisesRegex(ToolError, "At most 20 seed"):
            planning.generate_keyword_ideas(
                customer_id="1234567890",
                keywords=[f"kw{i}" for i in range(21)],
            )
        self.mock_get_client.assert_not_called()

    def test_twenty_seed_keywords_allowed(self):
        self.set_ideas_response([])
        planning.generate_keyword_ideas(
            customer_id="1234567890", keywords=[f"kw{i}" for i in range(20)]
        )
        self.assertEqual(len(self.ideas_request().keyword_seed.keywords), 20)

    def test_too_many_geo_targets(self):
        geos = [str(21100 + i) for i in range(11)]
        for call in (
            lambda: planning.generate_keyword_ideas(
                customer_id="1", keywords=["a"], geo_target_constants=geos
            ),
            lambda: planning.generate_keyword_historical_metrics(
                customer_id="1", keywords=["a"], geo_target_constants=geos
            ),
            lambda: planning.generate_keyword_forecast_metrics(
                customer_id="1",
                keywords=["a"],
                daily_budget_micros=1,
                geo_target_constants=geos,
            ),
        ):
            with self.assertRaisesRegex(ToolError, "At most 10"):
                call()
        self.mock_get_client.assert_not_called()

    def test_duplicate_geo_targets_are_merged(self):
        """An id and its resource name count once, so the API sees no dupes."""
        self.set_forecast_response(clicks=1.0)
        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            daily_budget_micros=50_000_000,
            geo_target_constants=["21137", "geoTargetConstants/21137", "2840"],
        )
        self.assertEqual(
            list(self.forecast_request().campaign.geo_target_constants),
            ["geoTargetConstants/21137", "geoTargetConstants/2840"],
        )

    def test_too_many_historical_keywords(self):
        with self.assertRaisesRegex(ToolError, "At most 10000"):
            planning.generate_keyword_historical_metrics(
                customer_id="1234567890",
                keywords=["k"] * 10001,
            )


class TestClientReuse(PlanningToolsTestCase):
    """Each tool call builds one Google Ads client, however many keywords."""

    def test_forecast_builds_one_client(self):
        self.set_forecast_response(clicks=1.0)
        planning.generate_keyword_forecast_metrics(
            customer_id="1234567890",
            keywords=[f"kw{i}" for i in range(50)],
            daily_budget_micros=50_000_000,
        )
        self.mock_get_client.assert_called_once()
        self.assertEqual(
            len(self.forecast_request().campaign.ad_groups[0].keywords), 50
        )

    def test_historical_with_month_range_builds_one_client(self):
        self.set_historical_response([])
        planning.generate_keyword_historical_metrics(
            customer_id="1234567890",
            keywords=["wills"],
            start_year_month="2026-01",
            end_year_month="2026-06",
        )
        self.mock_get_client.assert_called_once()

    def test_geo_suggestions_build_one_client(self):
        self.service.suggest_geo_target_constants.return_value = (
            geo_target_constant_service.SuggestGeoTargetConstantsResponse()
        )
        planning.suggest_geo_target_constants(location_names=["California"])
        self.mock_get_client.assert_called_once_with()
        self.mock_get_service.assert_called_once_with(
            self.client, "GeoTargetConstantService"
        )


class TestRateLimiting(PlanningToolsTestCase):
    """Calls are spaced to 1/s per customer and quota errors are retried."""

    def _ideas(self, customer_id="1234567890"):
        return planning.generate_keyword_ideas(
            customer_id=customer_id, keywords=["wills"]
        )

    def test_back_to_back_calls_are_spaced(self):
        self.set_ideas_response([])
        self._ideas()
        self._ideas()
        self.now += 0.25
        self._ideas()
        self.assertEqual(self.sleeps, [1.0, 0.75])

    def test_different_customers_are_not_throttled_together(self):
        self.set_ideas_response([])
        self._ideas("111")
        self._ideas("222")
        self.assertEqual(self.sleeps, [])

    def test_no_wait_after_quiet_period(self):
        self.set_ideas_response([])
        self._ideas()
        self.now += 5
        self._ideas()
        self.assertEqual(self.sleeps, [])

    def test_quota_error_retried_with_suggested_delay(self):
        self.service.generate_keyword_ideas.side_effect = [
            _quota_exception(retry_seconds=3),
            keyword_plan_idea_service.GenerateKeywordIdeaResponse(
                results=[_idea("wills", 10)]
            ),
        ]
        result = self._ideas()
        self.assertEqual(result["returned_ideas"], 1)
        self.assertEqual(self.service.generate_keyword_ideas.call_count, 2)
        self.assertIn(3.0, self.sleeps)

    def test_quota_error_without_delay_backs_off(self):
        self.service.generate_keyword_ideas.side_effect = [
            _quota_exception(),
            _quota_exception(),
            keyword_plan_idea_service.GenerateKeywordIdeaResponse(),
        ]
        self._ideas()
        self.assertEqual(self.service.generate_keyword_ideas.call_count, 3)
        self.assertEqual(self.sleeps, [1.0, 2.0])

    def test_gives_up_after_max_attempts(self):
        self.service.generate_keyword_ideas.side_effect = [
            _quota_exception(retry_seconds=1)
        ] * 5
        with self.assertRaisesRegex(ToolError, "Too many requests"):
            self._ideas()
        self.assertEqual(
            self.service.generate_keyword_ideas.call_count,
            planning._MAX_ATTEMPTS,
        )

    def test_long_retry_delay_is_not_waited_out(self):
        """A long delay means a daily quota; report it instead of sleeping."""
        self.service.generate_keyword_ideas.side_effect = [
            _quota_exception(
                retry_seconds=3600, quota_error_name="RESOURCE_EXHAUSTED"
            )
        ]
        with self.assertRaisesRegex(ToolError, "wait 3600 seconds"):
            self._ideas()
        self.assertEqual(self.service.generate_keyword_ideas.call_count, 1)
        self.assertEqual(self.sleeps, [])

    def test_non_quota_errors_are_not_retried(self):
        self.service.generate_keyword_historical_metrics.side_effect = (
            _google_ads_exception("Invalid keyword")
        )
        with self.assertRaisesRegex(ToolError, "Invalid keyword"):
            planning.generate_keyword_historical_metrics(
                customer_id="1234567890", keywords=["wills"]
            )
        self.assertEqual(
            self.service.generate_keyword_historical_metrics.call_count, 1
        )


if __name__ == "__main__":
    unittest.main()
