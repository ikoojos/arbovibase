"""Prediction contract (AD7): the only interface between models and the dashboard.

Every model, including whatever AutoML selects, is served through these schemas. Changing them is a
deliberate, versioned decision (bump CONTRACT_VERSION), because the dashboard depends on them.
"""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

CONTRACT_VERSION = '1.0'
Disease = Literal['dengue', 'chikungunya', 'zika']
AlertLevel = Literal['none', 'watch', 'alert']


class DataQualityCheck(BaseModel):
    name: str
    status: Literal['ok', 'warning', 'error']
    detail: str = ''


class DataQuality(BaseModel):
    status: Literal['ok', 'warning', 'error']
    checks: list[DataQualityCheck] = []


class Meta(BaseModel):
    contract_version: str = CONTRACT_VERSION
    disease: Disease
    model_name: str
    model_version: str
    trained_until: date | None = None
    data_cutoff: date = Field(description='Last complete epidemiological week (start date) used as input')
    issued_at: datetime
    data_quality: DataQuality
    unit: str = 'confirmed and probable cases per week, by municipality of residence and week of symptom onset'


class ForecastPoint(BaseModel):
    municipality: str = Field(description='IBGE code, 6 digits')
    state: str = Field(description='IBGE state code, 2 digits')
    target_week: date = Field(description='Start date (Sunday) of the epidemiological week forecast')
    horizon: int = Field(ge=1, le=4)
    median: float
    lower_80: float
    upper_80: float
    lower_95: float
    upper_95: float


class AlertStatus(BaseModel):
    municipality: str
    state: str
    level: AlertLevel = Field(description="'alert': forecast median reaches the threshold; "
                                          "'watch': only the 80% upper bound does")
    first_week: date | None = Field(None, description='First forecast week at the level shown')
    threshold: float = Field(description="Municipality's alert threshold (cases per week)")
    max_median: float


class Driver(BaseModel):
    name: str
    factor: float = Field(description='Multiplicative effect on the forecast (1.2 = raises it by 20%)')


class Explanation(BaseModel):
    municipality: str
    target_week: date
    horizon: int
    drivers: list[Driver]


class HistoryPoint(BaseModel):
    week: date
    known_cases: float = Field(description='Cases for this week as known at the data cutoff (recent weeks are incomplete)')
    expected_final: float | None = Field(None, description='Not provided by baseline models')


class ForecastResponse(BaseModel):
    meta: Meta
    forecasts: list[ForecastPoint]


class AlertResponse(BaseModel):
    meta: Meta
    alerts: list[AlertStatus]


class ExplanationResponse(BaseModel):
    meta: Meta
    explanations: list[Explanation]


class HistoryResponse(BaseModel):
    meta: Meta
    municipality: str
    history: list[HistoryPoint]
