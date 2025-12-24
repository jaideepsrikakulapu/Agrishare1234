from django.urls import path
from .views import predict,get_crop_info

urlpatterns = [
    path('predictcrop/', predict, name='predict_crop_view'),
    path('getinfo/',get_crop_info,name='ger_crop_info')
]