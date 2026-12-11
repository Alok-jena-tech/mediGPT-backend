import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base, get_db
from app.main import app
from app.models.user import User
from app.security import hash_password


async def _setup_test_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    return engine, session_factory


@pytest.mark.asyncio
async def test_register_login_and_me() -> None:
    engine, _ = await _setup_test_db()
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "patient@example.com",
                    "full_name": "Aarav Sharma",
                    "password": "Password123!",
                },
            )
            assert reg.status_code == 201
            assert reg.json()["user"]["role"] == "patient"

            login = await client.post(
                "/api/v1/auth/login",
                json={"email": "patient@example.com", "password": "Password123!"},
            )
            assert login.status_code == 200
            token = login.json()["access_token"]

            me = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert me.status_code == 200
            assert me.json()["email"] == "patient@example.com"
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_admin_manual_permissions_rbac() -> None:
    engine, session_factory = await _setup_test_db()
    try:
        async with session_factory() as db:
            super_admin = User(
                email="super@medigpt.com",
                full_name="Super Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                permissions={"permissions:manage": True},
            )
            editor_admin = User(
                email="editor@medigpt.com",
                full_name="Editor Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                permissions={"permissions:manage": False, "kb:manage": False},
            )
            db.add_all([super_admin, editor_admin])
            await db.commit()
            await db.refresh(editor_admin)
            editor_id = editor_admin.id

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Editor without permissions:manage is blocked (403)
            editor_login = await client.post(
                "/api/v1/auth/login",
                json={"email": "editor@medigpt.com", "password": "AdminPass123!"},
            )
            editor_token = editor_login.json()["access_token"]
            res_forbidden = await client.put(
                f"/api/v1/auth/admin/users/{editor_id}/permissions",
                headers={"Authorization": f"Bearer {editor_token}"},
                json={"permissions": {"kb:manage": True, "users:read": False}},
            )
            assert res_forbidden.status_code == 403

            # Super admin grants kb:manage=True and users:read=False to editor
            super_login = await client.post(
                "/api/v1/auth/login",
                json={"email": "super@medigpt.com", "password": "AdminPass123!"},
            )
            super_token = super_login.json()["access_token"]
            res_ok = await client.put(
                f"/api/v1/auth/admin/users/{editor_id}/permissions",
                headers={"Authorization": f"Bearer {super_token}"},
                json={"permissions": {"kb:manage": True, "users:read": False}},
            )
            assert res_ok.status_code == 200
            assert res_ok.json()["permissions"] == {"kb:manage": True, "users:read": False}
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
