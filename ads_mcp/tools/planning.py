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

"""Tools exposing the Keyword Planner API methods to the MCP server.

These tools support keyword research for landing pages and ads: discovering
new keyword ideas, looking up historical search volume / competition / CPC,
and forecasting clicks and cost for a candidate keyword list. Nothing in this
module creates or modifies anything in the Google Ads account.
"""

import datetime
import threading
import time
from typing import Any, Callable, Dict, List

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

import ads_mcp.utils as utils
from ads_mcp.tools import planning_trends
import google.auth.exceptions
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException
import grpc

planning_mcp = FastMCP("planning")

# The Google Ads API caps GenerateKeywordIdeas at 10,000 results per page. A
# single page is fetched and then sorted/truncated locally, so `limit` is the
# only knob callers need.
_MAX_PAGE_SIZE = 10000

# Request limits documented on the v25/v26 request messages. Checking them up
# front turns an opaque API error into an actionable message.
_MAX_SEED_KEYWORDS = 20
_MAX_GEO_TARGETS = 10
_MAX_HISTORICAL_KEYWORDS = 10000

# Keyword planning methods are limited to 1 request per second per customer
# id (https://developers.google.com/google-ads/api/docs/best-practices/quotas).
# Calls are spaced out locally so an agent iterating quickly does not trip it,
# and short-lived quota errors are retried.
_MIN_SECONDS_BETWEEN_CALLS = 1.0
_MAX_ATTEMPTS = 3
# Retry delays longer than this mean a longer-term quota (e.g. the daily
# operation limit) is exhausted; waiting inside a tool call would not help.
_MAX_RETRY_DELAY_SECONDS = 10.0
_RETRYABLE_QUOTA_ERRORS = (
    "RESOURCE_TEMPORARILY_EXHAUSTED",
    "RESOURCE_EXHAUSTED",
)

# The forecast start date must be in the future in the *account's* time zone,
# which can be up to a day ahead of the server's clock. Defaulting to two days
# out keeps the default valid for every account.
_DEFAULT_FORECAST_START_OFFSET_DAYS = 2
_DEFAULT_FORECAST_LENGTH_DAYS = 30

# Indirections so tests can control time without patching the time module.
_sleep: Callable[[float], None] = time.sleep
_monotonic: Callable[[], float] = time.monotonic

_throttle_lock = threading.Lock()
_next_call_at: Dict[str, float] = {}

# Account currency per customer id. Bid and CPC estimates are in the account's
# currency, which the planning responses do not state.
_currency_by_customer: Dict[str, str | None] = {}

# Expired or missing Application Default Credentials reach the tools in several
# shapes: a google-auth exception while building credentials, or a gRPC
# UNAVAILABLE ("Getting metadata from plugin failed with error:
# Reauthentication is needed...") when the token refresh fails mid-call. The
# latter reads like a Google outage, so both are turned into one clear error.
_REAUTH_COMMAND = (
    "gcloud auth application-default login "
    "--client-id-file=<path to your OAuth client JSON> "
    "--scopes=https://www.googleapis.com/auth/adwords,"
    "https://www.googleapis.com/auth/cloud-platform"
)
_AUTH_FAILURE_MARKERS = (
    "reauthentication is needed",
    "getting metadata from plugin failed",
    "invalid_grant",
    "token has been expired or revoked",
)

# MonthOfYear enum values are offset (UNSPECIFIED=0, UNKNOWN=1, JANUARY=2), so
# calendar month numbers must never be used as enum values directly. This
# table maps a 1-based calendar month to its enum *name*.
_MONTH_NAMES = (
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
)

# The forecast metrics the API can return, and when each one is populated.
_FORECAST_METRICS = (
    "clicks",
    "cost_micros",
    "average_cpc_micros",
    "conversions",
    "average_cpa_micros",
)

# The common language criterion ids quoted in the tool docstrings below were
# verified against
# https://developers.google.com/google-ads/api/data/codes-formats.


def _credentials_error(ex: Exception) -> ToolError | None:
    """Returns a clear ToolError if ``ex`` is a sign-in failure, else None."""
    if isinstance(ex, google.auth.exceptions.GoogleAuthError):
        detail = str(ex)
    elif isinstance(ex, grpc.RpcError):
        code = ex.code() if callable(getattr(ex, "code", None)) else None
        details = ex.details() if callable(getattr(ex, "details", None)) else ""
        detail = details or str(ex)
        if code != grpc.StatusCode.UNAUTHENTICATED and not any(
            marker in detail.lower() for marker in _AUTH_FAILURE_MARKERS
        ):
            return None
    elif isinstance(ex, GoogleAdsException):
        errors = getattr(ex.failure, "errors", [])
        try:
            is_auth = any(
                "authentication_error" in error.error_code for error in errors
            )
        except TypeError:
            is_auth = False
        if not is_auth:
            return None
        detail = utils.format_google_ads_error(ex)
    else:
        return None

    if utils.is_remote_oauth_mode():
        fix = (
            "Sign in to the Google Ads MCP server again (reconnect it in your "
            "MCP client), then retry the same call."
        )
    else:
        fix = (
            "Sign in again with:\n\n"
            f"  {_REAUTH_COMMAND}\n\n"
            "then retry the same call. If calls still fail after signing in, "
            "reconnect the MCP server (in Claude Code: /mcp)."
        )
    return ToolError(
        "Google Ads sign-in has expired or is missing. This is a local "
        f"credentials problem, not a Google outage. {fix}\n"
        f"Original error: {detail}"
    )


def _raise_tool_error(ex: GoogleAdsException) -> None:
    """Converts a GoogleAdsException into a ToolError and raises it."""
    raise _credentials_error(ex) or ToolError(
        utils.format_google_ads_error(ex)
    ) from ex


def _get_client(login_customer_id: str | int | None = None) -> GoogleAdsClient:
    """Builds a Google Ads client, turning sign-in failures into a ToolError."""
    try:
        return utils.get_googleads_client(login_customer_id=login_customer_id)
    except google.auth.exceptions.GoogleAuthError as ex:
        raise _credentials_error(ex) from ex


def _account_currency(client: GoogleAdsClient, customer_id: str) -> str | None:
    """Returns the account's currency code, or None if it cannot be read."""
    if customer_id not in _currency_by_customer:
        currency = None
        try:
            service = utils.get_googleads_service_from_client(
                client, "GoogleAdsService"
            )
            rows = service.search(
                customer_id=customer_id,
                query="SELECT customer.currency_code FROM customer LIMIT 1",
            )
            currency = (
                next((row.customer.currency_code for row in rows), None) or None
            )
        except (GoogleAdsException, grpc.RpcError) as ex:
            utils.logger.debug(
                "ads_mcp.planning could not read currency: %s", ex
            )
        _currency_by_customer[customer_id] = currency
    return _currency_by_customer[customer_id]


def _throttle(customer_id: str) -> None:
    """Waits until a planning call for ``customer_id`` is within the quota.

    Each caller reserves the next free slot under the lock and then sleeps
    outside it, so concurrent calls for the same customer are spaced out
    rather than all firing at once.
    """
    with _throttle_lock:
        now = _monotonic()
        slot = max(now, _next_call_at.get(customer_id, now))
        _next_call_at[customer_id] = slot + _MIN_SECONDS_BETWEEN_CALLS
    wait = slot - now
    if wait > 0:
        _sleep(wait)


def _quota_retry_delay(ex: GoogleAdsException, attempt: int) -> float | None:
    """Returns how long to wait before retrying, or None if not retryable.

    Only quota errors are retried. The API's suggested ``retry_delay`` is used
    when present; otherwise the delay backs off exponentially.
    """
    for error in getattr(ex.failure, "errors", []):
        try:
            quota_error = error.error_code.quota_error
            name = getattr(quota_error, "name", None)
        except AttributeError:
            continue
        if name not in _RETRYABLE_QUOTA_ERRORS:
            continue

        try:
            suggested = error.details.quota_error_details.retry_delay
            seconds = suggested.total_seconds()
        except AttributeError:
            seconds = 0.0
        return seconds if seconds > 0 else float(2 ** (attempt - 1))
    return None


def _call_planning_method(
    method: Callable[..., Any], customer_id: str, request: Any
) -> Any:
    """Calls a KeywordPlanIdeaService method with throttling and retries."""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        _throttle(customer_id)
        try:
            return method(request=request)
        except (google.auth.exceptions.GoogleAuthError, grpc.RpcError) as ex:
            error = _credentials_error(ex)
            if error:
                raise error from ex
            raise
        except GoogleAdsException as ex:
            delay = _quota_retry_delay(ex, attempt)
            if delay is None or attempt == _MAX_ATTEMPTS:
                _raise_tool_error(ex)
            if delay > _MAX_RETRY_DELAY_SECONDS:
                raise ToolError(
                    f"{utils.format_google_ads_error(ex)}\n"
                    "The Keyword Planner quota is exhausted. Google asks to "
                    f"wait {delay:.0f} seconds before retrying."
                ) from ex
            utils.logger.debug(
                "ads_mcp.planning quota error, retrying in %.1fs (attempt %s)",
                delay,
                attempt,
            )
            _sleep(delay)


def _normalize_resource(value: str, prefix: str) -> str:
    """Expands a bare id into a full resource name.

    ``"21137"`` becomes ``"geoTargetConstants/21137"``; values that already
    look like resource names are passed through unchanged.
    """
    value = value.strip()
    if "/" in value:
        return value
    return f"{prefix}/{value}"


def _normalize_geo_targets(geo_target_constants: List[str]) -> List[str]:
    """Normalizes geo target ids into unique resource names, in order.

    Raises a ToolError if more locations are given than the API accepts.
    """
    normalized = list(
        dict.fromkeys(
            _normalize_resource(geo, "geoTargetConstants")
            for geo in geo_target_constants
        )
    )
    if len(normalized) > _MAX_GEO_TARGETS:
        raise ToolError(
            f"At most {_MAX_GEO_TARGETS} `geo_target_constants` are allowed "
            f"per request; got {len(normalized)}. Split the locations across "
            "several calls."
        )
    return normalized


def _enum_value(
    client: GoogleAdsClient,
    type_name: str,
    enum_name: str,
    value: str,
    param: str,
):
    """Looks up an enum member by name, raising ToolError if it is invalid."""
    enum_type = getattr(client.get_type(type_name), enum_name)
    try:
        return enum_type[value.strip().upper()]
    except KeyError:
        valid = [
            member.name
            for member in enum_type
            if member.name not in ("UNSPECIFIED", "UNKNOWN")
        ]
        raise ToolError(
            f"Invalid {param} '{value}'. Valid values: {', '.join(valid)}."
        )


def _set_year_month(client: GoogleAdsClient, msg, value: str, param: str):
    """Populates a YearMonth message from a ``"YYYY-MM"`` string."""
    parts = value.strip().split("-")
    month = 0
    if len(parts) == 2:
        try:
            msg.year = int(parts[0])
            month = int(parts[1])
        except ValueError:
            month = 0

    if not 1 <= month <= 12:
        raise ToolError(
            f"Invalid {param} '{value}'. Expected the format 'YYYY-MM'."
        )

    month_enum = client.get_type("MonthOfYearEnum").MonthOfYear
    # Look the month up by name: the enum values are offset from the calendar
    # month numbers (JANUARY is 2, not 1).
    msg.month = month_enum[_MONTH_NAMES[month - 1]]


def _optional(msg, field: str) -> Any:
    """Returns an optional proto field's value, or None when it is unset.

    Unset optional fields would otherwise read as 0, which is
    indistinguishable from a real zero (e.g. "no data" vs "no searches").
    """
    return getattr(msg, field) if field in msg else None


def _format_monthly_volumes(monthly_search_volumes) -> Dict[str, int]:
    """Compacts monthly search volumes into a ``{"YYYY-MM": volume}`` dict."""
    volumes: Dict[str, int] = {}
    for volume in monthly_search_volumes:
        try:
            month = _MONTH_NAMES.index(volume.month.name) + 1
        except ValueError:
            # UNSPECIFIED/UNKNOWN months carry no usable date.
            continue
        volumes[f"{volume.year}-{month:02d}"] = volume.monthly_searches
    return volumes


def _format_keyword_metrics(
    metrics,
    include_monthly_search_volumes: bool = False,
    include_average_cpc: bool = False,
) -> Dict[str, Any]:
    """Shapes a KeywordPlanHistoricalMetrics message into a plain dict.

    Metrics the API did not return are reported as None rather than 0.
    """
    competition = metrics.competition.name
    formatted: Dict[str, Any] = {
        "avg_monthly_searches": _optional(metrics, "avg_monthly_searches"),
        "competition": (
            None if competition in ("UNSPECIFIED", "UNKNOWN") else competition
        ),
        "competition_index": _optional(metrics, "competition_index"),
        "low_top_of_page_bid_micros": _optional(
            metrics, "low_top_of_page_bid_micros"
        ),
        "high_top_of_page_bid_micros": _optional(
            metrics, "high_top_of_page_bid_micros"
        ),
    }

    if include_average_cpc:
        formatted["average_cpc_micros"] = _optional(
            metrics, "average_cpc_micros"
        )

    if include_monthly_search_volumes:
        monthly = _format_monthly_volumes(metrics.monthly_search_volumes)
        formatted["monthly_search_volumes"] = monthly
        formatted["trend"] = planning_trends.summarize_monthly_volumes(monthly)

    return formatted


def _add_days(date_str: str, days: int, param: str) -> str:
    """Returns ``date_str`` shifted by ``days``, keeping the YYYY-MM-DD form."""
    try:
        parsed = datetime.date.fromisoformat(date_str.strip())
    except ValueError:
        raise ToolError(
            f"Invalid {param} '{date_str}'. Expected the format 'YYYY-MM-DD'."
        )
    return (parsed + datetime.timedelta(days=days)).isoformat()


def _set_bidding_strategy(
    strategy_msg,
    bidding_strategy: str,
    daily_budget_micros: int | None,
    max_cpc_bid_micros: int | None,
) -> None:
    """Populates the bidding strategy oneof on a CampaignToForecast."""
    name = bidding_strategy.strip().upper()

    if name == "MAXIMIZE_CLICKS":
        if daily_budget_micros is None:
            raise ToolError(
                "`daily_budget_micros` is required for the MAXIMIZE_CLICKS "
                "bidding strategy."
            )
        maximize_clicks = strategy_msg.maximize_clicks_bidding_strategy
        maximize_clicks.daily_target_spend_micros = daily_budget_micros
        if max_cpc_bid_micros is not None:
            maximize_clicks.max_cpc_bid_ceiling_micros = max_cpc_bid_micros
    elif name == "MAXIMIZE_CONVERSIONS":
        if daily_budget_micros is None:
            raise ToolError(
                "`daily_budget_micros` is required for the "
                "MAXIMIZE_CONVERSIONS bidding strategy."
            )
        maximize_conversions = (
            strategy_msg.maximize_conversions_bidding_strategy
        )
        maximize_conversions.daily_target_spend_micros = daily_budget_micros
    elif name == "MANUAL_CPC":
        if max_cpc_bid_micros is None:
            raise ToolError(
                "`max_cpc_bid_micros` is required for the MANUAL_CPC bidding "
                "strategy."
            )
        manual_cpc = strategy_msg.manual_cpc_bidding_strategy
        manual_cpc.max_cpc_bid_micros = max_cpc_bid_micros
        if daily_budget_micros is not None:
            manual_cpc.daily_budget_micros = daily_budget_micros
    else:
        raise ToolError(
            f"Invalid bidding_strategy '{bidding_strategy}'. Valid values: "
            "MAXIMIZE_CLICKS, MAXIMIZE_CONVERSIONS, MANUAL_CPC."
        )


@planning_mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def generate_keyword_ideas(
    customer_id: str | int,
    keywords: List[str] = [],
    page_url: str | None = None,
    site: str | None = None,
    language: str | None = None,
    geo_target_constants: List[str] = [],
    keyword_plan_network: str = "GOOGLE_SEARCH",
    include_adult_keywords: bool = False,
    include_monthly_search_volumes: bool = False,
    limit: int = 50,
    login_customer_id: str | int | None = None,
) -> Dict[str, Any]:
    """Generates NEW keyword ideas with search volume and bid estimates.

    This is a research/discovery tool: it asks Google for keywords related to
    the seeds you provide. It does NOT list the keywords already present in an
    account - for that, use the `search` tool on the `ad_group_criterion`
    resource.

    ### Designing a landing page or ad copy
    This is the primary use case. When researching keywords for a page that is
    still being designed, seed with 3-10 candidate keywords derived from the
    page's topic and copy themes; `page_url` is optional and is most useful for
    analyzing a competitor's page or an existing draft. Call this tool
    iteratively as the copy themes evolve, then shortlist the best ideas and
    pass them to `generate_keyword_historical_metrics` for detail, and to
    `generate_keyword_forecast_metrics` to project clicks and cost.

    The Keyword Planner allows about one request per second per customer;
    calls are spaced out automatically, so prefer fewer, broader calls.

    Args:
        customer_id: The id of the customer. Punctuation is stripped, so
          123-456-7890 and 1234567890 are equivalent.
        keywords: Seed keywords or phrases to find related ideas for, at most
          20.
        page_url: A specific page URL to derive ideas from. May be combined
          with `keywords`.
        site: A whole domain to derive ideas from. Cannot be combined with
          `keywords` or `page_url`.
        language: Language constant to restrict ideas to, either an id or a
          full resource name ("1000" or "languageConstants/1000"). Common ids:
          1000=English, 1001=German, 1002=French, 1003=Spanish, 1004=Italian,
          1005=Japanese, 1010=Dutch, 1014=Portuguese, 1017=Chinese
          (simplified), 1019=Arabic, 1031=Russian, 1040=Vietnamese. For any
          other language, use the `search` tool on the `language_constant`
          resource to look up its id.
        geo_target_constants: Up to 10 locations to report volumes for, either
          ids or full resource names ("21137" or "geoTargetConstants/21137").
          Use `suggest_geo_target_constants` to resolve a place name into an
          id.
        keyword_plan_network: GOOGLE_SEARCH or GOOGLE_SEARCH_AND_PARTNERS.
        include_adult_keywords: Whether adult keywords may be returned.
        include_monthly_search_volumes: Adds a month-by-month search volume
          breakdown and a `trend` summary (see
          `generate_keyword_historical_metrics`) to each idea. This makes the
          response much larger, so only enable it when seasonality matters.
        limit: How many ideas to return. Ideas are sorted by average monthly
          searches (highest first) and then truncated, so raise this to see
          more of the long tail.
        login_customer_id: Optional manager customer ID to use as the
          login-customer-id header.

    Returns:
        A dict with `currency_code` (the account currency that bid estimates
        are in, or null if it could not be read), `total_ideas` (how many ideas
        the API reports in total), `fetched_ideas` (how many were fetched and
        ranked - at most 10,000), `returned_ideas` (how many are included after
        applying `limit`) and `ideas`, a list of dicts with the keyword text,
        average monthly searches, competition level and index, and
        top-of-page bid estimates in micros (1,000,000 micros = one unit of
        the account currency). A metric is null when Google has no data for
        it, which is common for low-volume keywords; null is not the same as
        zero. With monthly volumes, an idea whose monthly series exactly
        matches an earlier idea's carries `same_bucket_as` (see
        `generate_keyword_historical_metrics`).
    """
    if site and (keywords or page_url):
        raise ToolError(
            "`site` seeds ideas from a whole domain and cannot be combined "
            "with `keywords` or `page_url`."
        )

    if not (keywords or page_url or site):
        raise ToolError(
            "Provide at least one seed: `keywords`, `page_url` or `site`."
        )

    if len(keywords) > _MAX_SEED_KEYWORDS:
        raise ToolError(
            f"At most {_MAX_SEED_KEYWORDS} seed `keywords` are allowed per "
            f"request; got {len(keywords)}. Use the strongest seeds, or split "
            "them across several calls."
        )

    geo_targets = _normalize_geo_targets(geo_target_constants)

    client = _get_client(login_customer_id=login_customer_id)

    request = client.get_type("GenerateKeywordIdeasRequest")
    request.customer_id = utils.clean_customer_id(customer_id)
    request.include_adult_keywords = include_adult_keywords
    request.page_size = _MAX_PAGE_SIZE
    request.keyword_plan_network = _enum_value(
        client,
        "KeywordPlanNetworkEnum",
        "KeywordPlanNetwork",
        keyword_plan_network,
        "keyword_plan_network",
    )

    if language:
        request.language = _normalize_resource(language, "languageConstants")

    request.geo_target_constants.extend(geo_targets)

    # Exactly one seed may be set; the API models these as a oneof.
    if keywords and page_url:
        request.keyword_and_url_seed.url = page_url
        request.keyword_and_url_seed.keywords.extend(keywords)
    elif keywords:
        request.keyword_seed.keywords.extend(keywords)
    elif page_url:
        request.url_seed.url = page_url
    else:
        request.site_seed.site = site

    service = utils.get_googleads_service_from_client(
        client, "KeywordPlanIdeaService"
    )

    utils.logger.debug(
        "ads_mcp.planning.generate_keyword_ideas customer_id=%s limit=%s",
        request.customer_id,
        limit,
    )

    response = _call_planning_method(
        service.generate_keyword_ideas, request.customer_id, request
    )
    # Reading `results` off the pager uses only the page already fetched;
    # iterating the pager would silently request further pages.
    results = list(response.results)

    def _volume(result) -> int:
        searches = _optional(
            result.keyword_idea_metrics, "avg_monthly_searches"
        )
        return -1 if searches is None else searches

    results.sort(key=_volume, reverse=True)

    ideas = [
        {
            "text": result.text,
            **_format_keyword_metrics(
                result.keyword_idea_metrics,
                include_monthly_search_volumes=include_monthly_search_volumes,
            ),
        }
        for result in results[:limit]
    ]
    planning_trends.mark_same_buckets(ideas)

    return {
        "currency_code": _account_currency(client, request.customer_id),
        "total_ideas": max(response.total_size, len(results)),
        "fetched_ideas": len(results),
        "returned_ideas": len(ideas),
        "ideas": ideas,
    }


@planning_mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def generate_keyword_historical_metrics(
    customer_id: str | int,
    keywords: List[str],
    language: str | None = None,
    geo_target_constants: List[str] = [],
    keyword_plan_network: str = "GOOGLE_SEARCH",
    include_adult_keywords: bool = False,
    start_year_month: str | None = None,
    end_year_month: str | None = None,
    include_average_cpc: bool = True,
    include_monthly_search_volumes: bool = False,
    login_customer_id: str | int | None = None,
) -> Dict[str, Any]:
    """Looks up historical search volume, competition and CPC for keywords.

    Use this on a shortlist of keywords you already have - typically the ideas
    worth keeping from `generate_keyword_ideas` - to decide which terms the
    page copy and ad text should target. To discover new keywords instead, use
    `generate_keyword_ideas`; to read keywords already in an account, use the
    `search` tool on the `ad_group_criterion` resource.

    Close variants ("flag pull" / "flag pulls") may come back folded into one
    row (listed in `close_variants`) or as separate rows with identical
    numbers. Either way they are one bucket of demand: do not add them up.

    Args:
        customer_id: The id of the customer. Punctuation is stripped, so
          123-456-7890 and 1234567890 are equivalent.
        keywords: The keywords or phrases to look up, at most 10,000.
        language: Language constant to restrict metrics to, either an id or a
          full resource name ("1000" or "languageConstants/1000"). Common ids:
          1000=English, 1001=German, 1002=French, 1003=Spanish, 1004=Italian,
          1005=Japanese, 1010=Dutch, 1014=Portuguese, 1017=Chinese
          (simplified), 1019=Arabic, 1031=Russian, 1040=Vietnamese. For any
          other language, use the `search` tool on the `language_constant`
          resource to look up its id.
        geo_target_constants: Up to 10 locations to report volumes for, either
          ids or full resource names ("21137" or "geoTargetConstants/21137").
          Use `suggest_geo_target_constants` to resolve a place name into an
          id.
        keyword_plan_network: GOOGLE_SEARCH or GOOGLE_SEARCH_AND_PARTNERS.
        include_adult_keywords: Whether adult keywords may be returned.
        start_year_month: First month of the historical window, "YYYY-MM".
          Must be supplied together with `end_year_month`. Defaults to the
          API's own window (the last 12 months) when omitted. Data goes back
          at most 4 years.
        end_year_month: Last month of the historical window, "YYYY-MM".
        include_average_cpc: Whether to include the average CPC per keyword.
        include_monthly_search_volumes: Adds a month-by-month search volume
          breakdown and a `trend` summary to each keyword. Ask for a 24-month
          window to get the year-over-year change and to tell recurring
          spikes from one-offs.
        login_customer_id: Optional manager customer ID to use as the
          login-customer-id header.

    Returns:
        A dict with `currency_code` (the account currency that monetary values
        are in, or null if it could not be read) and `keywords`, a list of
        dicts with the keyword text, any close variants folded into it,
        average monthly searches, competition level and index, top-of-page
        bid estimates and (when requested) average CPC. All monetary values
        are in micros (1,000,000 micros = one unit of the account currency).
        A metric is null when Google has no data for it; null is not the same
        as zero.

        With monthly volumes, each keyword also has `monthly_search_volumes`
        ({"YYYY-MM": searches}) and `trend`, summarizing the last 12 months:
        `window`, `sparkline` (oldest to newest, scaled to the keyword's own
        range), `median_monthly_searches`, `direction` (rising / stable /
        declining, from `yoy_change_pct`, both null without the prior 12
        months; a one-off spike month is left out of the comparison),
        `seasonal` (peak month at least 2x the mean), `peak_month`,
        and `spike`: null, or the month at least 5x the median of the other
        eleven, with its `searches`, `avg_without_spike` and `recurring`
        (whether the same month spiked a year earlier; null without the prior
        year). A one-off spike inflates `avg_monthly_searches`; report
        `avg_without_spike` as typical demand instead. A keyword whose monthly
        series exactly matches an earlier row's carries `same_bucket_as` with
        that row's text.
    """
    if not keywords:
        raise ToolError("`keywords` must contain at least one keyword.")

    if len(keywords) > _MAX_HISTORICAL_KEYWORDS:
        raise ToolError(
            f"At most {_MAX_HISTORICAL_KEYWORDS} `keywords` are allowed per "
            f"request; got {len(keywords)}. Split them across several calls."
        )

    if bool(start_year_month) != bool(end_year_month):
        raise ToolError(
            "`start_year_month` and `end_year_month` must both be provided, "
            "or both omitted."
        )

    geo_targets = _normalize_geo_targets(geo_target_constants)

    client = _get_client(login_customer_id=login_customer_id)

    request = client.get_type("GenerateKeywordHistoricalMetricsRequest")
    request.customer_id = utils.clean_customer_id(customer_id)
    request.keywords.extend(keywords)
    request.include_adult_keywords = include_adult_keywords
    request.keyword_plan_network = _enum_value(
        client,
        "KeywordPlanNetworkEnum",
        "KeywordPlanNetwork",
        keyword_plan_network,
        "keyword_plan_network",
    )
    request.historical_metrics_options.include_average_cpc = include_average_cpc

    if language:
        request.language = _normalize_resource(language, "languageConstants")

    request.geo_target_constants.extend(geo_targets)

    if start_year_month and end_year_month:
        year_month_range = request.historical_metrics_options.year_month_range
        _set_year_month(
            client, year_month_range.start, start_year_month, "start_year_month"
        )
        _set_year_month(
            client, year_month_range.end, end_year_month, "end_year_month"
        )

    service = utils.get_googleads_service_from_client(
        client, "KeywordPlanIdeaService"
    )

    utils.logger.debug(
        "ads_mcp.planning.generate_keyword_historical_metrics "
        "customer_id=%s keywords=%s",
        request.customer_id,
        len(keywords),
    )

    response = _call_planning_method(
        service.generate_keyword_historical_metrics,
        request.customer_id,
        request,
    )

    metrics = []
    for result in response.results:
        row: Dict[str, Any] = {"text": result.text}
        if result.close_variants:
            row["close_variants"] = list(result.close_variants)
        row.update(
            _format_keyword_metrics(
                result.keyword_metrics,
                include_monthly_search_volumes=include_monthly_search_volumes,
                include_average_cpc=include_average_cpc,
            )
        )
        metrics.append(row)
    planning_trends.mark_same_buckets(metrics)

    return {
        "currency_code": _account_currency(client, request.customer_id),
        "keywords": metrics,
    }


@planning_mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def generate_keyword_forecast_metrics(
    customer_id: str | int,
    keywords: List[str],
    match_type: str = "BROAD",
    bidding_strategy: str = "MAXIMIZE_CLICKS",
    daily_budget_micros: int | None = None,
    max_cpc_bid_micros: int | None = None,
    language: str | None = None,
    geo_target_constants: List[str] = [],
    start_date: str | None = None,
    end_date: str | None = None,
    currency_code: str | None = None,
    login_customer_id: str | int | None = None,
) -> Dict[str, Any]:
    """Forecasts clicks and cost for a candidate keyword list.

    This is a what-if projection only: nothing is created or changed in the
    Google Ads account, and no campaign, ad group or keyword is saved. Use it
    after shortlisting keywords to sanity-check whether a proposed budget can
    buy meaningful traffic.

    Which metrics come back depends on the bidding strategy: MAXIMIZE_CLICKS
    and MANUAL_CPC forecast clicks (and average CPC); MAXIMIZE_CONVERSIONS
    forecasts conversions (and average CPA). Cost is forecast for all three.
    Impressions and CTR are not available from this API method.

    Args:
        customer_id: The id of the customer. Punctuation is stripped, so
          123-456-7890 and 1234567890 are equivalent.
        keywords: The keywords to forecast.
        match_type: Match type applied to every keyword: BROAD, PHRASE or
          EXACT.
        bidding_strategy: MAXIMIZE_CLICKS, MAXIMIZE_CONVERSIONS or MANUAL_CPC.
        daily_budget_micros: Daily spend target in micros. Required for
          MAXIMIZE_CLICKS and MAXIMIZE_CONVERSIONS, optional for MANUAL_CPC.
          1,000,000 micros = one unit of the account currency, so a $50/day
          budget is 50000000. The API enforces a minimum and reports it in
          the error if the budget is too low.
        max_cpc_bid_micros: Maximum CPC bid in micros. Required for MANUAL_CPC;
          for MAXIMIZE_CLICKS it is an optional bid ceiling, and it is ignored
          for MAXIMIZE_CONVERSIONS.
        language: Language constant to forecast for, either an id or a full
          resource name ("1000" or "languageConstants/1000"). Common ids:
          1000=English, 1001=German, 1002=French, 1003=Spanish, 1004=Italian,
          1005=Japanese, 1010=Dutch, 1014=Portuguese, 1017=Chinese
          (simplified), 1019=Arabic, 1031=Russian, 1040=Vietnamese. For any
          other language, use the `search` tool on the `language_constant`
          resource to look up its id.
        geo_target_constants: Up to 10 locations to forecast for, either ids
          or full resource names ("21137" or "geoTargetConstants/21137"). Use
          `suggest_geo_target_constants` to resolve a place name into an id.
        start_date: First day of the forecast period, "YYYY-MM-DD". Must be in
          the future in the account's time zone. Defaults to two days from
          today, which is valid for every time zone.
        end_date: Last day of the forecast period, "YYYY-MM-DD", within one
          year from today. Defaults to 30 days after the start date.
        currency_code: Three-letter currency code for the returned monetary
          values, for example "USD". Defaults to the account currency.
        login_customer_id: Optional manager customer ID to use as the
          login-customer-id header.

    Returns:
        A dict with the `forecast_period` used and the campaign-level totals
        the API returned (from clicks, cost_micros, average_cpc_micros,
        conversions and average_cpa_micros). Metrics the API did not forecast
        for this bidding strategy are omitted and listed in
        `unavailable_metrics`; they are not zero.
    """
    if not keywords:
        raise ToolError("`keywords` must contain at least one keyword.")

    geo_targets = _normalize_geo_targets(geo_target_constants)

    if not start_date:
        start = datetime.date.today() + datetime.timedelta(
            days=_DEFAULT_FORECAST_START_OFFSET_DAYS
        )
        start_date = start.isoformat()

    if not end_date:
        end_date = _add_days(
            start_date, _DEFAULT_FORECAST_LENGTH_DAYS, "start_date"
        )

    client = _get_client(login_customer_id=login_customer_id)

    match_type_enum = _enum_value(
        client,
        "KeywordMatchTypeEnum",
        "KeywordMatchType",
        match_type,
        "match_type",
    )

    request = client.get_type("GenerateKeywordForecastMetricsRequest")
    request.customer_id = utils.clean_customer_id(customer_id)

    if currency_code:
        request.currency_code = currency_code

    request.forecast_period.start_date = start_date
    request.forecast_period.end_date = end_date

    campaign = request.campaign

    if language:
        campaign.language_constants.append(
            _normalize_resource(language, "languageConstants")
        )

    campaign.geo_target_constants.extend(geo_targets)

    _set_bidding_strategy(
        campaign.bidding_strategy,
        bidding_strategy,
        daily_budget_micros,
        max_cpc_bid_micros,
    )

    # CampaignToForecast has no per-ad-group bids or negatives, and the
    # response only carries campaign-level totals, so splitting the keywords
    # across several ad groups would not change anything observable.
    ad_group = client.get_type("ForecastAdGroup")
    for keyword in keywords:
        keyword_info = client.get_type("KeywordInfo")
        keyword_info.text = keyword
        keyword_info.match_type = match_type_enum
        ad_group.keywords.append(keyword_info)
    campaign.ad_groups.append(ad_group)

    service = utils.get_googleads_service_from_client(
        client, "KeywordPlanIdeaService"
    )

    utils.logger.debug(
        "ads_mcp.planning.generate_keyword_forecast_metrics "
        "customer_id=%s keywords=%s period=%s..%s",
        request.customer_id,
        len(keywords),
        start_date,
        end_date,
    )

    response = _call_planning_method(
        service.generate_keyword_forecast_metrics,
        request.customer_id,
        request,
    )

    forecast = response.campaign_forecast_metrics
    result: Dict[str, Any] = {
        "forecast_period": {"start_date": start_date, "end_date": end_date},
    }
    unavailable = []
    for metric in _FORECAST_METRICS:
        value = _optional(forecast, metric)
        if value is None:
            unavailable.append(metric)
        else:
            result[metric] = value
    if unavailable:
        result["unavailable_metrics"] = unavailable
    return result


@planning_mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def suggest_geo_target_constants(
    location_names: List[str],
    locale: str | None = None,
    country_code: str | None = None,
) -> List[Dict[str, Any]]:
    """Resolves place names into geo target constant ids.

    Use this to turn a location the user mentioned ("California", "London")
    into the `geo_target_constants` value the other planning tools expect. No
    customer id is required.

    Place names are ambiguous across countries, so set `country_code` when the
    intended country is known - "Paris" matches locations in both France and
    the United States.

    Args:
        location_names: Place names to look up, for example
          ["California", "San Diego"].
        locale: Language to return location names in, for example "en".
          Defaults to English.
        country_code: Two-letter country code to restrict suggestions to, for
          example "US". Defaults to searching all countries.

    Returns:
        A list of dicts with the `search_term` that produced the suggestion and
        the matching constant's `resource_name`, `id`, `name`, `country_code`,
        `target_type` (Country, State, City, ...), `canonical_name` (the fully
        qualified name, useful for disambiguating) and `reach` (approximate
        number of reachable people).
    """
    if not location_names:
        raise ToolError(
            "`location_names` must contain at least one location name."
        )

    client = _get_client()

    request = client.get_type("SuggestGeoTargetConstantsRequest")
    request.location_names.names.extend(location_names)

    if locale:
        request.locale = locale

    if country_code:
        request.country_code = country_code

    service = utils.get_googleads_service_from_client(
        client, "GeoTargetConstantService"
    )

    utils.logger.debug(
        "ads_mcp.planning.suggest_geo_target_constants location_names=%s",
        location_names,
    )

    try:
        response = service.suggest_geo_target_constants(request=request)
    except GoogleAdsException as ex:
        _raise_tool_error(ex)
    except (google.auth.exceptions.GoogleAuthError, grpc.RpcError) as ex:
        error = _credentials_error(ex)
        if error:
            raise error from ex
        raise

    return [
        {
            "search_term": suggestion.search_term,
            "resource_name": suggestion.geo_target_constant.resource_name,
            "id": suggestion.geo_target_constant.id,
            "name": suggestion.geo_target_constant.name,
            "country_code": suggestion.geo_target_constant.country_code,
            "target_type": suggestion.geo_target_constant.target_type,
            "canonical_name": suggestion.geo_target_constant.canonical_name,
            "reach": suggestion.reach,
        }
        for suggestion in response.geo_target_constant_suggestions
    ]
