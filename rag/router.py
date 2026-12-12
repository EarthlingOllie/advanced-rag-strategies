import os, litellm
from litellm import RetryPolicy

from .models import JUDGE_MODEL, TRANSPORT_RETRIES

RETRY_POLICY = RetryPolicy(
    RateLimitErrorRetries=TRANSPORT_RETRIES,
    TimeoutErrorRetries=TRANSPORT_RETRIES,
    BadRequestErrorRetries=0,
    AuthenticationErrorRetries=0,
    ContentPolicyViolationErrorRetries=0,
    InternalServerErrorRetries=0,
    ServiceUnavailableErrorRetries=0,
    NotFoundErrorRetries=0,
    DefaultRetries=0,
)

ROUTER = litellm.Router(
    model_list=[
        {
            'model_name': 'infinity/*',
            'litellm_params': {
                'model': 'infinity/*',
                'api_base': os.getenv('INFINITY_API_BASE', 'http://localhost:7997')
            }
        },
        {
            'model_name': 'ragas-judge',
            'litellm_params': {
                'model': JUDGE_MODEL,
                'drop_params': True
            }
        },
        {
            'model_name': '*',
            'litellm_params': {
                'model': '*',
            }
        }
    ],
    num_retries=TRANSPORT_RETRIES,
    retry_policy=RETRY_POLICY,
    retry_after=1,
    # Exhausted retries must not cool down a deployment: the judge route has one deployment,
    # so a cooldown would refuse every later judge call and cascade into grader_failed.
    disable_cooldowns=True,
)
