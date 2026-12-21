"""Version-bound local exports. No caller-controlled paths, no business writes."""
import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from harness.orchestrator.medical_approval import MedicalApprovalManager, ReleaseError, digest

NOTICE = 'Publication approval is not medical expert validation. PubMed metadata and abstracts only; PDF/memory candidates are not approved references.'


class MedicalReportExport:
    def __init__(self, redis, root=None):
        self.redis = redis
        self.root = Path(root or os.environ.get('HARNESS_MEDICAL_ARTIFACT_ROOT', 'artifacts/medical_reports')).resolve()

    def key(self, tenant, artifact):
        if not re.fullmatch(r'[a-f0-9]{32}', artifact):
            raise ReleaseError('ARTIFACT_NOT_FOUND')
        return 'harness:medical_artifact:v1:' + digest([tenant, artifact])

    def path(self, artifact):
        self.key('', artifact)
        path = (self.root / (artifact + '.data')).resolve()
        if path.parent != self.root:
            raise ReleaseError('ARTIFACT_PATH_INVALID')
        return path

    async def create(self, principal, workflow, request_id, format):
        if format not in ('json', 'markdown'):
            raise ReleaseError('ARTIFACT_FORMAT_INVALID')
        published = await MedicalApprovalManager(self.redis).validate_publication(principal, workflow, request_id)
        report, permission = published['report'], published['permission']
        # Only the canonical approved report is exported, never a cached model response.
        envelope = dict(notice=NOTICE, workflow_id=workflow, approval_request_id=request_id,
                        report_hash=permission['report_hash'], evidence_content_hash=permission['evidence_content_hash'],
                        report=report)
        rendered = json.dumps(envelope, ensure_ascii=False, indent=2)
        if format == 'markdown':
            # Indented JSON is literal Markdown text: no executable HTML or model links.
            rendered = '# Medical research report\n\n' + NOTICE + '\n\n' + '\n'.join('    ' + line for line in rendered.splitlines()) + '\n'
        data = rendered.encode('utf-8')
        artifact = uuid.uuid4().hex
        metadata = dict(schema_version=1, artifact_id=artifact, tenant_id=principal['tenant_id'],
            workflow_id=workflow, approval_request_id=request_id, report_hash=permission['report_hash'],
            evidence_content_hash=permission['evidence_content_hash'], format=format,
            file_sha256=hashlib.sha256(data).hexdigest(), created_at=datetime.now(timezone.utc).isoformat())
        self.root.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
                temp = Path(f.name)
                f.write(data); f.flush(); os.fsync(f.fileno())
            os.replace(temp, self.path(artifact))
            # Recheck after rendering; a version change cannot mint a usable artifact.
            current = await MedicalApprovalManager(self.redis).validate_publication(principal, workflow, request_id)
            if current['permission'] != permission:
                raise ReleaseError('VERSION_CHANGED')
            if not await self.redis.set(self.key(principal['tenant_id'], artifact), json.dumps(metadata), nx=True, ex=86400):
                raise ReleaseError('ARTIFACT_STORE_UNAVAILABLE')
        except ReleaseError:
            raise
        except Exception:
            raise ReleaseError('ARTIFACT_STORE_UNAVAILABLE') from None
        finally:
            if temp is not None and temp.exists():
                temp.unlink()
        return {k: v for k, v in metadata.items() if k != 'tenant_id'}

    async def download(self, principal, workflow, artifact):
        try:
            raw = await self.redis.get(self.key(principal['tenant_id'], artifact))
            if not raw:
                raise ReleaseError('ARTIFACT_NOT_FOUND')
            meta = json.loads(raw)
            if (meta['schema_version'] != 1 or meta['tenant_id'] != principal['tenant_id'] or
                    meta['workflow_id'] != workflow or meta['artifact_id'] != artifact or
                    meta['format'] not in ('json', 'markdown')):
                raise ReleaseError('ARTIFACT_NOT_FOUND')
            published = await MedicalApprovalManager(self.redis).validate_publication(principal, workflow, meta['approval_request_id'])
            if any(meta[k] != published['permission'][k] for k in ('report_hash', 'evidence_content_hash')):
                raise ReleaseError('VERSION_CHANGED')
            data = self.path(artifact).read_bytes()
            if hashlib.sha256(data).hexdigest() != meta['file_sha256']:
                raise ReleaseError('ARTIFACT_HASH_MISMATCH')
            return data, meta['format']  # immutable bytes, no FileResponse read-after-check race
        except ReleaseError:
            raise
        except Exception:
            raise ReleaseError('ARTIFACT_STORE_UNAVAILABLE') from None
