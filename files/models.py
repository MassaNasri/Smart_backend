from django.db import models
from events.models import Event

class File(models.Model):
    FILE_TYPE_CHOICES = (
        ('image', 'Image'),
        ('document', 'Document'),
    )

    event = models.ForeignKey(
        Event,
        related_name='files',
        on_delete=models.CASCADE
    )

    file = models.FileField(upload_to='uploads/')
    
    file_type = models.CharField(
        max_length=20,
        choices=FILE_TYPE_CHOICES
    )

    extracted_text = models.TextField(
        blank=True,
        help_text="النص المستخرج من الملف (للبحث)"
    )

    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.file_type} - Event: {self.event.title}"
