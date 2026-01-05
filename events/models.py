
from django.db import models
import uuid

class Event(models.Model):
    # رقم فريد للفعالية (أفضل من ID للعرض)
    uuid = models.UUIDField(default=uuid.uuid4, editable=False, unique=True)

    title = models.CharField(max_length=255)
    description = models.TextField(blank=True)

    location = models.CharField(
        max_length=255,
        blank=True,
        help_text="مكان الفعالية"
    )

    date = models.DateField()

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.title
