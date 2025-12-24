from django.urls import path;
from .views import predict,get_disease_info;

urlpatterns = [
    path('predictdisease/', predict, name='predict_disease'),
    path('get_info_ds/',get_disease_info,name='get_disease_info')
    
]