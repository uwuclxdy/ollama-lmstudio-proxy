---
agent:
  instructions: Use this search API to find relevant content across this site with keywords or natural-language queries, instead of crawling individual pages. Results are returned in Markdown.
  endpoint: https://docs.ollama.com/.well-known/search?q={query}
  method: GET
  documentation: https://developers.cloudflare.com/ai-search/how-to/search-for-agents/
---

> ## Documentation Index
> Fetch the complete documentation index at: https://docs.ollama.com/llms.txt
> Use this file to discover all available pages before exploring further.

# API keys

> Create and manage API and device keys

Create API keys from your team account to use the team's shared balance.

## Choose a key owner

| Owner | Use for | When you leave the team |
| - | - | - |
| **You** | Your tools and scripts | We revoke the key |
| **Team** | Your team's services and applications | The key works until an admin revokes it |

Team admins and members can create either type. On Enterprise plans, only admins can create team-owned keys.

## Create a key

1. Open [Keys](https://ollama.com/settings/keys) in your team account.
2. Select **Create API key** and enter a name.
3. Under **Owner**, select **You** or **Team**.
4. Select **Create** and copy the key.

Send the key in the `Authorization: Bearer` header when calling `https://ollama.com/api`. See [Creating an API key](https://docs.ollama.com/cloud/api.md) for an example. Keep keys out of browser code and source control.

## Review and revoke keys

The **API keys** tab lists each key's owner. Team-owned keys have a **Team** label.

Admins can revoke any of the team's API keys. Members can revoke their own keys. To revoke a team-owned key, ask an admin, even if you created it.

Select the trash icon beside a key and confirm to revoke it.

We recommend regularly rotating API keys as a best security practice.

## Connect a device

In the Ollama app or CLI, sign in and select your team account. The **Device keys** tab lists connected installations and their owners. Admins can revoke a device key to remove that installation's access.
