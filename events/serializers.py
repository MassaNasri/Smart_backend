from rest_framework import serializers
from .models import Event
from files.models import File
class FileSerializer(serializers.ModelSerializer):
    class Meta:
        model = File
        fields = ['id', 'file', 'file_type']
class EventSerializer(serializers.ModelSerializer):
    files = FileSerializer(many=True, read_only=True)
    cover = serializers.SerializerMethodField()

    class Meta:
        model = Event
        fields = [
            'id',
            'uuid',
            'title',
            'description',
            'location',
            'date',
            'created_at',
            'files',
            'cover',
        ]
    
    def get_cover(self, obj):
        img = obj.files.filter(file_type='image').order_by('uploaded_at').first()
        return img.file.url if img else None
