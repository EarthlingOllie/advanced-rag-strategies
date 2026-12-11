import os, litellm

ROUTER = litellm.Router(model_list=[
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
            'model': 'anthropic/claude-sonnet-5-5',
            'drop_params': True
        }
    },
    {
        'model_name': '*',
        'litellm_params': {
            'model': '*',
        }
    }
])