from django.urls import path
from .views import (
    EventCreateAPIView,
    EventListAPIView,
    EventDetailAPIView,
    EventSearchAPIView
)

urlpatterns = [
    path('create/', EventCreateAPIView.as_view()),
    path('', EventListAPIView.as_view()),
    path('<uuid:uuid>/', EventDetailAPIView.as_view()),
    path('search/', EventSearchAPIView.as_view()),
]