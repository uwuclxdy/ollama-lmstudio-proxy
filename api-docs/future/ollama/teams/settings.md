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

# Team settings

> Change your team's name and profile picture.

Sign in to your team account and open [Team settings](https://ollama.com/settings/team). Your role, **Admin** or **Member**, appears next to the team name.

Only admins can change the team's name and profile picture. Members can view the settings and member list.

## Change the team name

1. Select **Edit** next to the team name.
2. Enter the new name.
3. Select **Save**.

The new name appears in Team settings and the account menu.

## Change the team profile picture

1. Select the team profile picture.
2. Choose a PNG or JPEG image.

The image uploads automatically.

## Missing settings

If **Team** is missing, select your team account with **Switch account**. If you can't edit the name or picture, ask an admin to make the change or [update your role](https://docs.ollama.com/teams/members.md#change-a-role).

See [Members and roles](https://docs.ollama.com/teams/members.md) for access settings and [Usage and billing](https://docs.ollama.com/teams/usage.md) for subscription changes.
