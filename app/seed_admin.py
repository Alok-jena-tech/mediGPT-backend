import argparse
import asyncio

from sqlalchemy import func, select

from app.database import AsyncSessionLocal, create_tables, engine
from app.models.user import User
from app.security import hash_password

DEFAULT_ADMIN_PERMISSIONS: dict[str, bool] = {
    "users:read": True,
    "users:manage": True,
    "permissions:manage": True,
    "kb:manage": True,
    "ai_config:manage": True,
}


def build_permission_map(enabled_codes: list[str] | None) -> dict[str, bool]:
    """Build an explicit true/false permission map."""
    if not enabled_codes:
        return dict(DEFAULT_ADMIN_PERMISSIONS)

    perm_map = {code: False for code in DEFAULT_ADMIN_PERMISSIONS}
    for code in enabled_codes:
        perm_map[code] = True
    return perm_map


async def create_admin(
    email: str, name: str, password: str, enabled_codes: list[str] | None
) -> None:
    await create_tables()
    normalized_email = email.strip().lower()
    perm_map = build_permission_map(enabled_codes)

    async with AsyncSessionLocal() as db:
        user = await db.scalar(
            select(User).where(func.lower(User.email) == normalized_email)
        )
        if not user:
            user = User(
                email=normalized_email,
                full_name=name.strip(),
                password_hash=hash_password(password),
                role="admin",
                permissions=perm_map,
            )
            db.add(user)
        else:
            user.role = "admin"
            user.permissions = perm_map

        await db.commit()
        print(f"Admin saved: {user.email} | permissions={user.permissions}")

    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create or promote a MediGPT Admin")
    parser.add_argument("--email", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument(
        "--permissions",
        nargs="+",
        default=None,
        help="Permission codes to set True (omit for all True)",
    )
    args = parser.parse_args()
    asyncio.run(create_admin(args.email, args.name, args.password, args.permissions))
