# Sherpa and Slack

## Is there an "Add to Slack" button?

Not one that works by itself. An "Add to Slack" button connects a workspace to a server that somebody already runs for everyone, and Sherpa has no such server. Each organization runs its own copy, so its messages and volunteers' details stay with it.

What works for anyone who may add apps to their workspace is a link that opens Slack with the whole app filled in:

**[Create the Slack app](https://api.slack.com/apps?new_app=1&manifest_json=%7B%22display_information%22%3A%7B%22name%22%3A%22Sherpa%22%2C%22description%22%3A%22Walks%20new%20volunteers%20through%20onboarding%22%2C%22background_color%22%3A%22%231f4d3a%22%7D%2C%22features%22%3A%7B%22agent_view%22%3A%7B%22agent_description%22%3A%22Sherpa%20gives%20each%20new%20volunteer%20an%20onboarding%20plan%2C%20answers%20questions%20from%20your%20handbook%2C%20and%20books%20orientation.%22%2C%22suggested_prompts%22%3A%5B%7B%22title%22%3A%22What%27s%20next%20for%20me%3F%22%2C%22message%22%3A%22What%27s%20my%20next%20onboarding%20step%3F%22%7D%2C%7B%22title%22%3A%22Book%20orientation%22%2C%22message%22%3A%22When%20can%20I%20come%20to%20orientation%3F%22%7D%5D%7D%2C%22app_home%22%3A%7B%22home_tab_enabled%22%3Atrue%2C%22messages_tab_enabled%22%3Atrue%2C%22messages_tab_read_only_enabled%22%3Afalse%7D%2C%22bot_user%22%3A%7B%22display_name%22%3A%22Sherpa%22%2C%22always_online%22%3Atrue%7D%7D%2C%22oauth_config%22%3A%7B%22scopes%22%3A%7B%22bot%22%3A%5B%22app_mentions%3Aread%22%2C%22assistant%3Awrite%22%2C%22channels%3Ajoin%22%2C%22channels%3Aread%22%2C%22channels%3Awrite.invites%22%2C%22chat%3Awrite%22%2C%22files%3Aread%22%2C%22files%3Awrite%22%2C%22im%3Ahistory%22%2C%22im%3Aread%22%2C%22im%3Awrite%22%2C%22users%3Aread%22%5D%7D%7D%2C%22settings%22%3A%7B%22event_subscriptions%22%3A%7B%22bot_events%22%3A%5B%22agent_session_stopped%22%2C%22app_home_opened%22%2C%22app_mention%22%2C%22message.im%22%2C%22team_join%22%5D%7D%2C%22interactivity%22%3A%7B%22is_enabled%22%3Atrue%7D%2C%22org_deploy_enabled%22%3Afalse%2C%22socket_mode_enabled%22%3Atrue%2C%22token_rotation_enabled%22%3Afalse%7D%7D)**

You press Create, copy two tokens and give them to your copy of Sherpa. [The steps](setup.md#3-create-the-slack-app).

One app belongs to one copy of Sherpa and one workspace. For a second workspace, make a second app and run a second copy.

## What it may do

The link asks for these permissions and no others:

| Permission | What Sherpa does with it |
|---|---|
| `im:history`, `im:read`, `im:write` | read and answer direct messages people send it, and write to a new member first |
| `chat:write` | post its messages |
| `app_mentions:read` | see a message in a channel when somebody mentions it |
| `channels:read` | see the names and descriptions of public channels |
| `channels:join`, `channels:write.invites` | add a volunteer to a public channel you picked. It has to be in the channel to do that |
| `users:read` | see who joined, their name, time zone and language, and who is an admin |
| `files:read` | read the PDFs and playbooks a coordinator sends it |
| `files:write` | send the calendar file for orientation |
| `assistant:write` | show what it's doing while it works. It works without this one |

And one for the `xapp-` token: `connections:write`, to open the connection to Slack.

**What it can't do:** read channels. It has no permission for that, so it sees only the messages that mention it. It can't see people's messages to each other or their email addresses, and nothing of a private channel unless somebody adds it there and mentions it.

## How it's connected

Sherpa calls Slack and keeps that connection open. Slack calls this Socket Mode. Nothing on the internet has to be able to reach your computer, so there's no address, certificate or open port to look after.

If the connection drops, Sherpa opens it again and looks for what it missed.

## Changing or removing it

- **Its name or picture:** on the app's page at [api.slack.com/apps](https://api.slack.com/apps), under Basic Information.
- **New tokens:** make them on the same page, then run the setup again and choose "New ones".
- **Remove it:** on that page, Basic Information, **Delete App**. Then `docker compose down --volumes` stops Sherpa and deletes all it knew, backups included.
