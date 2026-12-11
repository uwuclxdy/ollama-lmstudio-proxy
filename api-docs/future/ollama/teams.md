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

# Teams

> Shared cloud usage, billing, and team management.

The Team plan includes shared usage and billing. See [pricing](https://ollama.com/pricing) for plan details.

## Create a team

1. Sign in to [Ollama](https://ollama.com/signin) and open [Create a team](https://ollama.com/teams/new).
2. Enter a team name and select **Continue to checkout**.
3. Complete checkout, then invite your teammates on the [Team settings](https://ollama.com/settings/team) page by email or invite link.
4. You become the team's first admin. Visit [Members and roles](https://docs.ollama.com/teams/members.md) to edit permissions for other team members.

## Join a team

Open your invitation and sign in or create an account with the invited email address.

Your personal and team accounts are separate. If they use the same email address, they share a login. See [Members and roles](https://docs.ollama.com/teams/members.md) for invitation details. If you’ve used your personal account for cloud models, billing, or publishing models, you can switch between your personal and team accounts. Otherwise, you’ll only see your team account.

To switch between a team and personal account, open the account menu in [Settings](https://ollama.com/settings) and select **Switch account**. Check the account name before managing members, billing, or API keys.

## Manage your team

> [card] [Team settings](https://docs.ollama.com/teams/settings.md)
>
> Change your team's name and profile picture.

> [card] [Members and roles](https://docs.ollama.com/teams/members.md)
>
> Invite teammates and manage access.

> [card] [Usage and billing](https://docs.ollama.com/teams/usage.md)
>
> Review usage, add credits, and manage billing.

> [card] [API keys](https://docs.ollama.com/teams/api-keys.md)
>
> Create keys for your tools and team services.
