from django.urls import path
from .views import (
    ImageSearchAPIView,
    TextSearchAPIView,
    FileNameSearchAPIView,
    EventNameSearchAPIView,
    DateSearchAPIView
)

urlpatterns = [
    path("search/image/", ImageSearchAPIView.as_view()),
    path("search/text/", TextSearchAPIView.as_view()),
    path("search/file-name/", FileNameSearchAPIView.as_view()),
    path("search/event-name/", EventNameSearchAPIView.as_view()),
    path("search/date/", DateSearchAPIView.as_view()),
]