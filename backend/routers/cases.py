import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from models.request_models import CaseCreateRequest, CaseUpdateRequest
from models.response_models import (
    CaseInfo,
    CaseListResponse,
    CaseDetailResponse,
    ErrorResponse,
)
from routers.deps import require_user_id

router = APIRouter(prefix="/api/cases", tags=["案件档案管理"])

# 仍是进程内存储（持久化是后续数据层改造项），但每条记录强制绑定 user_id。
_cases_db: dict[str, dict] = {}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _owned_case(case_id: str, user_id: str) -> dict:
    case = _cases_db.get(case_id)
    if not case or case.get("user_id") != user_id:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "message": "案件不存在", "detail": f"未找到ID为{case_id}的案件"},
        )
    return case


@router.get("", response_model=CaseListResponse)
async def list_cases(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
    user_id: str = Depends(require_user_id),
):
    all_cases = [c for c in _cases_db.values() if c.get("user_id") == user_id]
    all_cases.sort(key=lambda x: x["updated_at"], reverse=True)
    total = len(all_cases)
    start = (page - 1) * page_size
    end = start + page_size
    page_cases = all_cases[start:end]
    return CaseListResponse(
        cases=[CaseInfo(**c) for c in page_cases],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post("", response_model=CaseInfo, responses={400: {"model": ErrorResponse}})
async def create_case(req: CaseCreateRequest, user_id: str = Depends(require_user_id)):
    case_id = str(uuid.uuid4())[:8]
    now = _now()
    case_data = {
        "id": case_id,
        "title": req.title,
        "case_type": req.case_type,
        "description": req.description or "",
        "plaintiff": req.plaintiff or "",
        "defendant": req.defendant or "",
        "status": "进行中",
        "created_at": now,
        "updated_at": now,
        "user_id": user_id,
    }
    _cases_db[case_id] = case_data
    return CaseInfo(**case_data)


@router.get("/{case_id}", response_model=CaseDetailResponse, responses={404: {"model": ErrorResponse}})
async def get_case(case_id: str, user_id: str = Depends(require_user_id)):
    case = _owned_case(case_id, user_id)
    return CaseDetailResponse(**case, conversations=[], documents=[])


@router.put("/{case_id}", response_model=CaseInfo, responses={404: {"model": ErrorResponse}})
async def update_case(case_id: str, req: CaseUpdateRequest, user_id: str = Depends(require_user_id)):
    case = _owned_case(case_id, user_id)
    update_data = req.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        if value is not None:
            case[key] = value
    case["updated_at"] = _now()
    return CaseInfo(**case)


@router.delete("/{case_id}", responses={404: {"model": ErrorResponse}})
async def delete_case(case_id: str, user_id: str = Depends(require_user_id)):
    _owned_case(case_id, user_id)
    del _cases_db[case_id]
    return {"message": "删除成功", "case_id": case_id}


@router.post("/{case_id}/search-similar", responses={404: {"model": ErrorResponse}})
async def search_similar_cases(case_id: str, user_id: str = Depends(require_user_id)):
    """根据案件描述搜索相似案例"""
    case = _owned_case(case_id, user_id)

    description = case.get("description", "") or case.get("title", "")
    if not description:
        return {"case_id": case_id, "similar_cases": "案件描述为空，无法搜索相似案例"}

    try:
        from tools.deli_tools import search_case

        result = await search_case.ainvoke({"keyword": description})
        return {"case_id": case_id, "similar_cases": result}
    except Exception as e:
        return {"case_id": case_id, "similar_cases": f"搜索失败: {str(e)}"}


@router.post("/search-cases")
async def search_cases_api(keyword: str, user_id: str = Depends(require_user_id)):
    """搜索法律案例"""
    try:
        from tools.deli_tools import search_case

        result = await search_case.ainvoke({"keyword": keyword})
        return {"keyword": keyword, "results": result}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={"code": 500, "message": "案例搜索失败", "detail": str(e)},
        )
