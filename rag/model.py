import os, litellm

model_router = litellm.Router(model_list=[
    {
        'model_name': 'infinity/*',
        'litellm_params': {
            'model': 'infinity/*',
            'api_base': os.getenv('INFINITY_API_BASE', 'http://localhost:7997')
        }
    },
    {
        'model_name': '*',
        'litellm_params': {
            'model': '*',
        }
    }
])