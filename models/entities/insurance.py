"""Insurance policy extraction schema."""

from .base import BaseExtractionResult, ExtractedField


class InsurancePolicy(BaseExtractionResult):
    policy_number: ExtractedField
    holder_name: ExtractedField
    coverage_type: ExtractedField
    effective_date: ExtractedField
    expiration_date: ExtractedField
    premium: ExtractedField
    deductible: ExtractedField
    coverage_limit: ExtractedField
    provider_name: ExtractedField
