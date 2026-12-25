
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


# Step 1: Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Step 2: Load environment variables from project-root .env
# Load the environment file from marketplace_agent/.
ENV_FILE = PROJECT_ROOT / "marketplace_agent" / ".env"
load_dotenv(ENV_FILE)


# Step 3: Read marketplace configuration
API_BASE_URL = os.getenv(
    "MARKETPLACE_API_BASE_URL",
    "http://localhost:8080"
)

ACCESS_TOKEN = os.getenv("MARKETPLACE_ACCESS_TOKEN")


# Step 4: Create the MCP server
mcp = FastMCP("marketplace-mcp-server")


# Step 5: Expose product retrieval as an MCP tool
@mcp.tool()
async def get_all_products() -> dict:
    """
    Retrieve all available products from the marketplace.

    Use this tool when users ask about:
    - Available products
    - Product catalog
    - Product names and prices
    - All marketplace products
    """

    # Step 6: Check whether authentication is configured
    if not ACCESS_TOKEN:
        return {
            "status": "ERROR",
            "message": "Marketplace authentication is not configured."
        }

    # Step 7: Construct the Spring Boot endpoint
    url = f"{API_BASE_URL.rstrip('/')}/api/products"

    # Step 8: Prepare HTTP headers
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {ACCESS_TOKEN}"
    }

    try:
        # Step 9: Create an asynchronous HTTP client
        async with httpx.AsyncClient(timeout=10.0) as client:

            # Step 10: Call Spring Boot API
            response = await client.get(
                url,
                headers=headers
            )

        # Step 11: Handle authentication failures
        if response.status_code == 401:
            return {
                "status": "UNAUTHORIZED",
                "message": "Marketplace authentication failed. Refresh the JWT."
            }

        if response.status_code == 403:
            return {
                "status": "FORBIDDEN",
                "message": "You are not authorized to access products."
            }

        # Step 12: Handle other unsuccessful responses
        if not response.is_success:
            return {
                "status": "ERROR",
                "message": f"Marketplace API returned HTTP {response.status_code}"
            }

        # Step 13: Convert JSON response into Python objects
        products = response.json()

        # Step 14: Validate the response format
        if not isinstance(products, list):
            return {
                "status": "ERROR",
                "message": "Unexpected marketplace response format."
            }

        # Step 15: Return products to the MCP client
        return {
            "status": "SUCCESS",
            "count": len(products),
            "products": products
        }

    except httpx.TimeoutException:
        return {
            "status": "ERROR",
            "message": "Marketplace API request timed out."
        }

    except httpx.RequestError:
        return {
            "status": "ERROR",
            "message": "Unable to connect to marketplace backend."
        }

    except ValueError:
        return {
            "status": "ERROR",
            "message": "Marketplace returned invalid JSON."
        }


@mcp.tool()
async def update_product(
    product_id: str,
    name: str,
    description: str,
    price: float
) -> dict:
    """
    Update an existing marketplace product.

    Args:
        product_id: ID of the product to update.
        name: Updated product name.
        description: Updated product description.
        price: Updated product price.
    """

    # Check whether marketplace authentication is configured.
    if not ACCESS_TOKEN:
        return {
            "status": "ERROR",
            "message": "Marketplace authentication is not configured."
        }

    # Validate the product details.
    if not product_id.strip():
        return {"status": "ERROR", "message": "Product ID is required."}

    if not name.strip():
        return {"status": "ERROR", "message": "Product name is required."}

    if price < 0:
        return {"status": "ERROR", "message": "Price cannot be negative."}

    # Construct the Spring Boot API URL.
    url = f"{API_BASE_URL.rstrip('/')}/api/products/{product_id}"

    # Prepare the request headers.
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {ACCESS_TOKEN}"
    }

    # Prepare the request body expected by Spring Boot.
    payload = {
        "id": product_id,
        "name": name,
        "description": description,
        "price": price
    }

    try:
        # Send PUT request to update the product.
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.put(
                url,
                headers=headers,
                json=payload
            )

        # Handle authentication failures.
        if response.status_code == 401:
            return {
                "status": "UNAUTHORIZED",
                "message": "Marketplace authentication failed."
            }

        if response.status_code == 403:
            return {
                "status": "FORBIDDEN",
                "message": "You are not authorized to update products."
            }

        # Handle other unsuccessful responses.
        if not response.is_success:
            return {
                "status": "ERROR",
                "http_status": response.status_code,
                "message": response.text[:500]
            }

        # Return the updated product.
        return {
            "status": "SUCCESS",
            "message": "Product updated successfully.",
            "product": response.json()
        }

    except httpx.TimeoutException:
        return {
            "status": "ERROR",
            "message": "Marketplace API request timed out."
        }

    except httpx.RequestError:
        return {
            "status": "ERROR",
            "message": "Unable to connect to marketplace backend."
        }

    except ValueError:
        return {
            "status": "ERROR",
            "message": "Marketplace returned invalid JSON."
        }

# Step 16: Start the MCP server using STDIO
if __name__ == "__main__":
    mcp.run(transport="stdio")
